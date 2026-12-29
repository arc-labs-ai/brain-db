//! Wire-protocol conformance corpus.
//!
//! This is the reference oracle for third-party client authors and the
//! acceptance gate for the wire format. It pins the on-the-wire byte layout
//! of a representative payload per opcode family to committed golden files.
//!
//! How it works:
//!
//! - Each case constructs a fixed `RequestBody`, `ResponseBody`, or `Frame`
//!   value with fixed operation metadata where applicable, encodes it,
//!   and compares the bytes against a committed golden file.
//! - The `write_conformance_corpus` example generates a candidate corpus in
//!   the output directory given as its one argument; it has no default.
//! - For every case we also decode the golden bytes and assert they round-trip
//!   back to the original value.
//!
//! Fixture layout under `tests/conformance/corpus/`:
//!
//! - `<name>.bin`  — the exact wire bytes (the contract).
//! - `<name>.json` — a JSON mirror of the envelope and body, or the frame header
//!   and payload hex for full frames.
//! - `index.json`  — manifest: every case's name, opcode (hex), kind, length.
//!
//! `RequestBody` / `ResponseBody` do not implement `Serialize` (they dispatch
//! to CBOR via `encode()`). The body portion of the JSON mirror comes from
//! the serializable inner payload struct.
//!
//! Determinism: ciborium serializes a fixed value reproducibly. Each case is
//! built and encoded twice and the bytes are compared, so any nondeterministic
//! field ordering surfaces as a failure rather than being papered over.

use brain_protocol::{
    ExtractionMode, LifecycleFailureCause, LifecycleStage, MemoryLifecycleWire, MemoryPipelineWire,
    MemoryRowCounts,
};
use std::fs;
#[cfg(not(test))]
use std::io::{self, Write};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmitReceiptRow, AdmitRows, AssertionId, AssertionSetRows,
    ComposeDisposition, ComposeReceiptRow, ComposeRows, DerivationGeneration, DerivationKey,
    DerivationReceipt, DetectFindings, OpenedRole, PlacementFailure, ReferentKeyKind, RefusedWords,
    RoleOpening, SchemaGenerationId, StageState,
};
use brain_core::nodes::relation::{GenericRelationSlot, OpenRelationLabel, RelationRole};
use brain_core::nodes::source_context::SourceIdentity;
use brain_core::nodes::{
    Assertion, AssertionKind, AssertionParts, AssertionPredicate, AssertionTimeBound,
    AssertionTimeBounds, Citation, CitedValue, CreatedAt, Fallback, Modality as AssertionModality,
    Polarity as AssertionPolarity, PredicateResolution, Recurrence, ReferenceLabel,
    ReferenceResolution, Role, RoleReference, SegmentSource, StructuralSlot, Value, Zone,
};
use brain_core::nodes::{Attachment, AudienceMember, Source, SourceContext, SourceContextParts};
use brain_core::time::{CivilDateTime, Span, TimePoint, TimePrecision, ZoneOffset};
use brain_core::{EntityId, MemoryId};
use serde::Serialize;
#[cfg(test)]
use {
    brain_core::nodes::assertion_derivation::AdmissionReason,
    brain_core::{nodes::EventInterval, EntityTypeId, PredicateId},
    ciborium::Value as Cbor,
};

use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthOkPayload, AuthPayload, HelloCapabilities, HelloPayload,
    ServerFeatures, SpacePermissions, WelcomePayload,
};
use brain_protocol::envelope::error::{ErrorDetails, ErrorResponse};
use brain_protocol::envelope::response::{ErrorCategoryWire, ErrorCodeWire};
use brain_protocol::envelope::{
    carries_envelope, RequestEnvelope, ResponseEnvelope, ServerRequestId, TraceContext,
};
use brain_protocol::error::{ErrorCategory, ErrorCode};
use brain_protocol::ops::admin::{
    AdminApproveMergeRequest, AdminApproveMergeResponse, AdminListMergeProposalsRequest,
    AdminListMergeProposalsResponse, AdminListPendingContradictionsRequest,
    AdminListPendingContradictionsResponse, AdminRejectMergeRequest, AdminRejectMergeResponse,
    ContradictionAuditView, MergeProposalView,
};
use brain_protocol::ops::assertion_read::{
    AdmitReceiptRowView, AdmitReceiptView, AssertionInspectRow, AssertionInspectView,
    ComposeReceiptRowView, ComposeReceiptView, CreatedAtView, DerivationReceiptView,
    DetectReceiptView, InspectCollection, InspectCursor, InspectCursors, InspectPage,
    OpenedRoleView, PromotedAssertionView, PromotedTimeView, ReceiptRows, SourceContextView,
    DERIVATION_RECEIPT_MAX_ROWS,
};
use brain_protocol::ops::capabilities::{
    Capabilities, GetCapabilitiesRequest, GetCapabilitiesResponse,
};
use brain_protocol::ops::embed_credential::{
    EmbedCredentialDeleteRequest, EmbedCredentialDeleteResponse, EmbedCredentialGetRequest,
    EmbedCredentialGetResponse, EmbedCredentialProbeOutcome, EmbedCredentialPutRequest,
    EmbedCredentialPutResponse, EmbedCredentialView,
};
#[cfg(test)]
use brain_protocol::ops::memory::{
    validate_event_operator, EventIncompleteReasonWire, EventOperandWire, EventOperatorWire,
    EventPageValueWire, EventProjectionWire, EventResultWire, EventValueWire, EventWitnessWire,
    EventWitnessesWire, InspectOccurrence, InspectOccurrenceKind, InspectProjection, InspectSieve,
    InspectSieveReason, MemoryInspectDiagnostics, MultihopRecallTrace, RecallTraceHydration,
    RecallTraceHydrationOutcome, RecallTraceIdentity, RecallTraceOverlay, TraceCitation,
    TraceOccurrenceId, TraceSection, TraceSpan,
};
use brain_protocol::ops::memory::{
    ClientRequestId, InspectQuestionWire, MatchedQuestionSourceWire, MemoryInspectSection,
    MemoryInspectSectionName, MemoryResult, MemorySourceWire, RecallTraceDiagnostics,
    RecallTraceScore, RecallTraceScorerPromotion,
};
use brain_protocol::ops::query::{
    FusionConfigWire, QueryExplainRequest, QueryExplainResponse, QueryRequest, QueryTraceRequest,
    QueryTraceResponse, RetrieverSelectionWire, RetrieverWire, TimeRangeWire,
};
use brain_protocol::ops::receipt_lookup::{
    ReceiptLookupBy, ReceiptLookupRequest, ReceiptLookupResponse,
};
use brain_protocol::ops::relation::{RelationEvidence, RelationIdentity, RelationSource};
use brain_protocol::ops::space_state::{
    Count, Known, MemoryKindCounts, SchemaRederivationStatus, SpaceCounts, SpaceStateRequest,
    SpaceStateResponse, SpaceStatusRequest, SpaceStatusResponse, StoreClassBytes, UnknownReason,
};
use brain_protocol::receipt::{Receipt, ReceiptOutcome};
use brain_protocol::schema::validator::{SourceSpan, ValidationError, ValidationErrorCode};
use brain_protocol::{
    ActAs, AnswerShapeWire, ByeRequest, CancelStreamAck, CancelStreamRequest, CancellationReason,
    ClaimStateWire, ClaimView, ClientPongRequest, EdgeDirectionWire, EdgeKindWire, EmptyReasonWire,
    EncodeGraphEdge, EncodeGraphNode, EncodeRequest, EncodeResponse, EncodeStageArtifact,
    EncodeStageGraph, EncodeStageKeywordField, EncodeStageRecord, EncodeTrace,
    EncodeTraceArtifacts, EncodeTraceDedup, EncodeTraceEntity, EncodeTraceIndex,
    EncodeTraceRelation, EncodeTraceStage, EncodeTraceStageStatus, EncodeTraceStatement,
    EncodeVectorDirectRequest, EntityCreateRequest, EntityCreateResponse, EntityGetRequest,
    EntityGetResponse, EntityListItem, EntityListRequest, EntityListResponseFrame,
    EntityMergeRequest, EntityMergeResponse, EntityRenameRequest, EntityRenameResponse,
    EntityResolveRequest, EntityResolveResponse, EntityTombstoneRequest, EntityTombstoneResponse,
    EntityTypeListItem, EntityTypeListRequest, EntityTypeListResponseFrame, EntityUnmergeRequest,
    EntityUnmergeResponse, EntityUpdateRequest, EntityUpdateResponse, EntityView, EventType,
    EvidenceRefWire, ExtractorListItem, ExtractorListRequest, ExtractorListResponseFrame,
    ForgetMode, ForgetRequest, ForgetResponse, Frame, GraphEdge, GraphFetchRequest,
    GraphFetchResponseFrame, GraphNode, InferenceKind, InferenceStep, LinkRequest, LinkResponse,
    LlmCredentialDeleteRequest, LlmCredentialDeleteResponse, LlmCredentialGetRequest,
    LlmCredentialGetResponse, LlmCredentialPutRequest, LlmCredentialPutResponse,
    LlmCredentialVerifyRequest, LlmCredentialVerifyResponse, LlmCredentialView,
    MaterializeProceduralRequest, MaterializeProceduralResponse, MemoryEdgeWire,
    MemoryInspectRequest, MemoryInspectResponse, MemoryKindWire, MemoryListDirWire, MemoryListItem,
    MemoryListRequest, MemoryListResponseFrame, MemoryListSortWire, MemoryListTotalWire,
    ObservationInput, Opcode, PingRequest, PlanBudget, PlanRequest, PlanResponseFrame, PlanState,
    PlanStatus, PlanStep, PlanTrace, PlanTraceDirection, PlanTraceMeetingPoint, PlanTraceNode,
    PongResponse, RankedItemKindWire, ReasonRequest, ReasonResponseFrame, ReasonStatus,
    ReasonTrace, ReasonTraceBase, ReasonTraceCandidate, ReasonTraceCentroid,
    ReasonTraceEdgeCandidate, ReasonTraceIdWithText, ReasonTraceScoreBreakdown,
    ReasonTraceScoredId, ReasonTraceWalk, RecallRequest, RecallResponseFrame, RecallTrace,
    RecallTraceAssembly, RecallTraceDropReason, RecallTraceDroppedId, RecallTraceEmbed,
    RecallTraceFilterChain, RecallTraceGap, RecallTraceProjectorDrop,
    RecallTraceProjectorDropCause, RecallTraceRerank, RecallTraceResolution,
    RecallTraceResolutionOutcome, RecallTraceRetriever, RecallTraceRetrieverStatus,
    RecallTraceStatementSource, RelationCreateRequest, RelationCreateResponse, RelationGetRequest,
    RelationGetResponse, RelationListFromRequest, RelationListFromResponseFrame,
    RelationListToRequest, RelationListToResponseFrame, RelationSupersedeRequest,
    RelationSupersedeResponse, RelationTombstoneRequest, RelationTombstoneResponse,
    RelationTraverseRequest, RelationTraverseResponseFrame, RelationView, RequestBody,
    ResolutionOutcomeWire, ResolvedCell, ResponseBody, RetrieverNameWire, SchemaDropRequest,
    SchemaDropResponse, SchemaGetRequest, SchemaGetResponse, SchemaListItemWire, SchemaListRequest,
    SchemaListResponseFrame, SchemaReplaceRequest, SchemaReplaceResponse, SchemaScope,
    SchemaUploadRequest, SchemaUploadResponse, SchemaValidateRequest, SchemaValidateResponse,
    SchemaValidationErrorWire, ServerPingResponse, SessionCreateRequest, SessionCreateResponse,
    SessionDeleteRequest, SessionDeleteResponse, SessionListRequest, SessionListResponse,
    SessionView, ShapeDispositionWire, SimilarityFilter, SpaceCreateRequest, SpaceCreateResponse,
    SpaceDeleteRequest, SpaceDeleteResponse, SpaceListRequest, SpaceListResponse, SpaceView,
    StageKind, StatementCreateRequest, StatementCreateResponse, StatementGetRequest,
    StatementGetResponse, StatementHistoryRequest, StatementHistoryResponseFrame,
    StatementKindWire, StatementListRequest, StatementListResponseFrame, StatementObjectWire,
    StatementResolveConflictRequest, StatementResolveConflictResponse, StatementRetierRequest,
    StatementRetierResponse, StatementRetractRequest, StatementRetractResponse,
    StatementSupersedeRequest, StatementSupersedeResponse, StatementTombstoneRequest,
    StatementTombstoneResponse, StatementValueWire, StatementView, StatementVoidRequest,
    StatementVoidResponse, SubscribeRequest, SubscriptionEvent, SubscriptionFilter, TransitionKind,
    TraversalPathWire, TraversalStepWire, TxnAbortRequest, TxnAbortResponse, TxnBeginRequest,
    TxnBeginResponse, TxnCommitRequest, TxnCommitResponse, UnlinkRequest, UnlinkResponse,
    UnsubscribeRequest, UnsubscribeResponse, VerifyOutcome, WantWire,
};

// Fixed byte patterns. No clock, no randomness — fixtures are reproducible.
const RID: [u8; 16] = [0x11; 16];
const SPACE: [u8; 16] = [0x22; 16];
/// Structured wire space selector string (client-supplied). The server
/// derives the 16-byte storage id from it; the corpus pins the CBOR of
/// the string form.
const SPACE_STR: &str = "support-bot:user123";
const FP: [u8; 16] = [0x33; 16];
const EID: [u8; 16] = [0x44; 16];
const SID: [u8; 16] = [0x55; 16];
const STORED_SCHEMA_GENERATION: SchemaGenerationId = SchemaGenerationId::from_bytes([0x66; 32]);
const INSPECT_MEMORY: MemoryId = MemoryId::pack(7, 42, 3);
const INSPECT_TEXT: &str = "niraj works on brain";
const INSPECT_FACT: &str = "Niraj works on Brain.";
// Fixed Brain acceptance time in Unix nanoseconds.
const INGESTED_AT: u64 = 1_700_000_000_123_000_000;
/// Fixed statement event time — 2026-01-01T00:00:00Z in unix nanos.
const EVENT_AT: u64 = 1_767_225_600_000_000_000;

/// Equivalent of a packed `MemoryId` with fixed shard / slot / version.
fn mid() -> u128 {
    ((7u128) << 72) | ((42u128) << 56) | 0x12_3456_u128
}

// ---------------------------------------------------------------------------
// Case model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Request,
    Response,
    Frame,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Kind::Request => "request",
            Kind::Response => "response",
            Kind::Frame => "frame",
        }
    }
}

/// Decodes the golden bytes and returns `Err(reason)` on any mismatch.
type RoundTripFn = Box<dyn Fn(&[u8]) -> Result<(), String>>;
/// Rebuilds and re-encodes the case value from scratch (determinism check).
type ReencodeFn = Box<dyn Fn() -> Vec<u8>>;

struct Case {
    name: &'static str,
    opcode: Opcode,
    kind: Kind,
    bytes: Vec<u8>,
    json: String,
    /// Decode the golden bytes and assert equality with the source value.
    roundtrip: RoundTripFn,
    /// Rebuild and re-encode from scratch; used by the determinism self-check.
    reencode: ReencodeFn,
}

fn request_envelope(opcode: Opcode) -> Option<RequestEnvelope> {
    carries_envelope(opcode).then(|| {
        if opcode == Opcode::EncodeReq {
            RequestEnvelope {
                trace_context: Some(TraceContext {
                    traceparent: *b"00-11111111111111111111111111111111-2222222222222222-01",
                    tracestate: Some("fixture=conformance".into()),
                }),
                idempotency_key: Some([0x33; 16]),
                client_request_id: None,
                timeout_ms: None,
            }
        } else {
            RequestEnvelope::default()
        }
    })
}

fn response_envelope(body: &ResponseBody) -> Option<ResponseEnvelope> {
    let opcode = body.opcode();
    // Subscription events follow a separate envelope-only opening frame.
    if !carries_envelope(opcode) || opcode == Opcode::SubscribeEvent {
        return None;
    }
    let (op, outcome) = match body {
        ResponseBody::Error(error) => {
            let code = error.code as u16;
            let outcome = if matches!(
                error.category,
                ErrorCategoryWire::Internal | ErrorCategoryWire::OperatorIntervention
            ) {
                ReceiptOutcome::Failed { code }
            } else {
                ReceiptOutcome::Refused { code }
            };
            (Opcode::EncodeReq.as_u16(), outcome)
        }
        _ => (opcode.as_u16() & !0x80, ReceiptOutcome::Ok),
    };
    let server_request_id = ServerRequestId(u128::from_be_bytes(RID));
    Some(ResponseEnvelope {
        server_request_id,
        receipt: Receipt::new(op, server_request_id, outcome),
        trace_id: Some(RID),
    })
}

fn encode_request(body: &RequestBody, envelope: Option<&RequestEnvelope>) -> Vec<u8> {
    let mut bytes = Vec::new();
    if let Some(envelope) = envelope {
        envelope
            .encode_into(&mut bytes)
            .expect("encode request envelope");
    }
    bytes.extend(body.encode());
    bytes
}

fn encode_response(body: &ResponseBody, envelope: Option<&ResponseEnvelope>) -> Vec<u8> {
    let mut bytes = Vec::new();
    if let Some(envelope) = envelope {
        envelope.encode_into(&mut bytes);
    }
    bytes.extend(body.encode());
    bytes
}

fn checked_body<'a, E: PartialEq + std::fmt::Debug>(
    golden: &'a [u8],
    expected: Option<&E>,
    decode: impl FnOnce(&'a [u8]) -> Result<(E, &'a [u8]), brain_protocol::ProtocolError>,
) -> Result<&'a [u8], String> {
    let Some(expected) = expected else {
        return Ok(golden);
    };
    let (got, body) = decode(golden).map_err(|error| format!("envelope decode failed: {error}"))?;
    if &got != expected {
        return Err(format!("envelope mismatch: {got:?} != {expected:?}"));
    }
    Ok(body)
}

fn payload_json<E: Serialize, P: Serialize>(envelope: Option<&E>, body: &P) -> String {
    #[derive(Serialize)]
    struct PayloadMirror<'a, E, P> {
        envelope: &'a E,
        body: &'a P,
    }
    match envelope {
        Some(envelope) => json_of(&PayloadMirror { envelope, body }),
        None => json_of(body),
    }
}

#[test]
fn txn_commit_and_abort_round_trip_with_act_as() {
    let body = [
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id: [0x88; 16],
            act_as: sample_encode_act_as().act_as,
        }),
        RequestBody::TxnAbort(TxnAbortRequest {
            txn_id: [0x88; 16],
            act_as: sample_encode_act_as().act_as,
        }),
    ];
    for request in body {
        assert_eq!(
            RequestBody::decode(request.opcode(), &request.encode()),
            Ok(request)
        );
    }
}

fn req_case<P: Serialize>(name: &'static str, body: RequestBody, payload_mirror: &P) -> Case {
    let opcode = body.opcode();
    let envelope = request_envelope(opcode);
    req_case_with_envelope(name, body, payload_mirror, envelope)
}

fn req_case_with_envelope<P: Serialize>(
    name: &'static str,
    body: RequestBody,
    payload_mirror: &P,
    envelope: Option<RequestEnvelope>,
) -> Case {
    let opcode = body.opcode();
    let bytes = encode_request(&body, envelope.as_ref());
    let json = payload_json(envelope.as_ref(), payload_mirror);
    let expected = body.clone();
    let reencode_envelope = envelope.clone();
    Case {
        name,
        opcode,
        kind: Kind::Request,
        bytes,
        json,
        roundtrip: Box::new(move |golden| {
            let payload = checked_body(golden, envelope.as_ref(), RequestEnvelope::decode_prefix)?;
            let got =
                RequestBody::decode(opcode, payload).map_err(|e| format!("decode failed: {e}"))?;
            if got == expected {
                Ok(())
            } else {
                Err(format!("round-trip mismatch: {got:?} != {expected:?}"))
            }
        }),
        reencode: Box::new(move || encode_request(&body, reencode_envelope.as_ref())),
    }
}

fn resp_case<P: Serialize>(name: &'static str, body: ResponseBody, payload_mirror: &P) -> Case {
    let opcode = body.opcode();
    let envelope = response_envelope(&body);
    let bytes = encode_response(&body, envelope.as_ref());
    let json = payload_json(envelope.as_ref(), payload_mirror);
    let expected = body.clone();
    Case {
        name,
        opcode,
        kind: Kind::Response,
        bytes,
        json,
        roundtrip: Box::new(move |golden| {
            let payload = checked_body(golden, envelope.as_ref(), ResponseEnvelope::decode_prefix)?;
            let got =
                ResponseBody::decode(opcode, payload).map_err(|e| format!("decode failed: {e}"))?;
            if got == expected {
                Ok(())
            } else {
                Err(format!("round-trip mismatch: {got:?} != {expected:?}"))
            }
        }),
        reencode: Box::new(move || encode_response(&body, response_envelope(&body).as_ref())),
    }
}

/// Full-frame case. `payload` is the already-encoded body bytes (for
/// `EncodeVectorDirect` this already includes the trailing f32 section, since
/// `RequestBody::encode` appends it). Round-trips via `Frame::decode`.
fn frame_case(
    name: &'static str,
    opcode: Opcode,
    flags: u8,
    stream_id: u32,
    payload: Vec<u8>,
) -> Case {
    let frame = Frame::new(opcode.as_u16(), flags, stream_id, payload.clone());
    let bytes = frame.encode();
    let json = json_of(&FrameMirror {
        opcode_hex: format!("0x{:04X}", opcode.as_u16()),
        flags,
        stream_id,
        payload_len: payload.len(),
        payload_hex: hex(&payload),
    });
    let expected = frame.clone();
    let reenc_opcode = opcode.as_u16();
    let reenc_payload = payload.clone();
    Case {
        name,
        opcode,
        kind: Kind::Frame,
        bytes,
        json,
        roundtrip: Box::new(move |golden| {
            let (got, rest) = Frame::decode(golden).map_err(|e| format!("decode failed: {e}"))?;
            if !rest.is_empty() {
                return Err(format!("decoder left {} trailing bytes", rest.len()));
            }
            if got == expected {
                Ok(())
            } else {
                Err(format!("round-trip mismatch: {got:?} != {expected:?}"))
            }
        }),
        reencode: Box::new(move || {
            Frame::new(reenc_opcode, flags, stream_id, reenc_payload.clone()).encode()
        }),
    }
}

#[derive(Serialize)]
struct FrameMirror {
    opcode_hex: String,
    flags: u8,
    stream_id: u32,
    payload_len: usize,
    payload_hex: String,
}

fn json_of<T: Serialize>(v: &T) -> String {
    serde_json::to_string_pretty(v).expect("value must serialize to JSON")
}

fn hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

// ---------------------------------------------------------------------------
// Sample value builders (fixed; mirror the in-crate unit tests).
// ---------------------------------------------------------------------------

fn sample_hello() -> HelloPayload {
    HelloPayload {
        client_id: "brain-conformance/1".into(),
        protocol_version: brain_protocol::connection::handshake::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    }
}

fn sample_welcome() -> WelcomePayload {
    WelcomePayload {
        server_id: "brain-server/conformance".into(),
        connection_id: SID,
        capabilities: HelloCapabilities { streaming: true },
        server_features: ServerFeatures {
            max_payload_size: 16 * 1024 * 1024 - 1,
            max_concurrent_streams: 1024,
            idle_timeout_seconds: 300,
            auth_methods: vec![AuthMethod::Token, AuthMethod::Mtls],
        },
    }
}

fn civil_created_at() -> CreatedAtView {
    let dt = CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap();
    (&CreatedAt::new(TimePoint::Civil(dt), TimePrecision::Minute, None).unwrap()).into()
}

fn sample_source_context(text: &str) -> SourceContextView {
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(civil_created_at().validate().unwrap()),
            creator: Some(SourceIdentity::new("alice".into()).unwrap()),
            submitter: Some(SourceIdentity::new("archive-import".into()).unwrap()),
            audience: vec![
                AudienceMember {
                    agent: SourceIdentity::new("Bo".into()).unwrap(),
                    primary: true,
                },
                AudienceMember {
                    agent: SourceIdentity::new("Chen".into()).unwrap(),
                    primary: false,
                },
            ],
            source: Some(Source {
                id: Some("note-42".into()),
                title: Some("Observations".into()),
                part_of: Some("journal-7".into()),
            }),
            attachments: vec![Attachment {
                media_type: "image/png".into(),
                text: "Observation".into(),
            }],
            lang: Some("en".into()),
            region: Some("US".into()),
            segments: vec![SegmentSource::new(
                Span::new(0, text.len() as u32).unwrap(),
                Some(
                    CreatedAt::new(
                        TimePoint::Instant(1_667_000_000_000_000_000),
                        TimePrecision::Second,
                        Some(Zone::Offset(ZoneOffset::UTC)),
                    )
                    .unwrap(),
                ),
                Some(SourceIdentity::new("Morgan".into()).unwrap()),
            )],
        },
        text,
    )
    .unwrap();
    (&source).into()
}

fn sample_encode() -> EncodeRequest {
    let text = "the sky is blue";
    EncodeRequest {
        text: text.into(),
        session_id: 1,
        txn_id: None,
        source_context: Some(sample_source_context(text)),
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

/// An ENCODE carrying an `act_as` effective-identity selector. Exercises
/// the impersonation wire path from a trusted service principal.
fn sample_encode_act_as() -> EncodeRequest {
    EncodeRequest {
        text: "on behalf of a tenant".into(),
        session_id: 1,
        txn_id: None,
        source_context: None,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn sample_encode_vector_direct() -> EncodeVectorDirectRequest {
    let text = "precomputed";
    EncodeVectorDirectRequest {
        text: text.into(),
        source_context: Some(sample_source_context(text)),
        vector: vec![1.0, 0.5, -0.25, 0.125],
        model_fingerprint: FP,
        session_id: 1,
        kind: MemoryKindWire::Episodic,
        salience_hint: 0.25,
        edges: Vec::new(),
        txn_id: None,
        deduplicate: false,
        act_as: None,
    }
}

fn sample_encode_response() -> EncodeResponse {
    EncodeResponse {
        memory_id: mid(),
        was_deduplicated: false,
        salience: 0.5,
        auto_edges_added: 1,
        lsn: 42,
        space_id: SPACE,
        session_id: 1,
        kind: MemoryKindWire::Episodic,
        ingested_at: INGESTED_AT,
        edges_out_count: 1,
        embedding_model_fp: FP,
        pending_stages: vec![StageKind::AutoEdge],
        has_active_schema: true,
        trace: None,
        processing_lag: 0,
    }
}

/// An ENCODE response carrying a populated `trace` — the synchronous
/// write-analysis timeline plus the artifacts the write produced. Mirrors
/// `resp_recall_trace`: exercises the opt-in `trace = true` wire path.
fn sample_encode_response_trace() -> EncodeResponse {
    let mut resp = sample_encode_response();
    resp.trace = Some(EncodeTrace {
        stages: vec![
            EncodeTraceStage {
                name: "validate".into(),
                status: EncodeTraceStageStatus::Ok,
                latency_us: 3,
                detail: String::new(),
                artifact: None,
            },
            EncodeTraceStage {
                name: "embed".into(),
                status: EncodeTraceStageStatus::Ok,
                latency_us: 1200,
                detail: "dim=384".into(),
                artifact: Some(EncodeStageArtifact {
                    vector: vec![0.1, -0.2, 0.3, 0.4],
                    ..Default::default()
                }),
            },
            EncodeTraceStage {
                name: "reserve".into(),
                status: EncodeTraceStageStatus::Ok,
                latency_us: 5,
                detail: String::new(),
                artifact: None,
            },
            EncodeTraceStage {
                name: "persist".into(),
                status: EncodeTraceStageStatus::Ok,
                latency_us: 800,
                detail: "lsn=42".into(),
                artifact: Some(EncodeStageArtifact {
                    record: Some(EncodeStageRecord {
                        memory_id: mid(),
                        kind: 0,
                        salience: 0.5,
                        ingested_at: INGESTED_AT,
                        created_at: Some(civil_created_at()),
                        vector_dim: 384,
                        text_len: 42,
                        lsn: 42,
                    }),
                    ..Default::default()
                }),
            },
            EncodeTraceStage {
                name: "extractor".into(),
                status: EncodeTraceStageStatus::Ok,
                latency_us: 42_000,
                detail: "entities=2 statements=1 relations=0 audit=Succeeded".into(),
                artifact: Some(EncodeStageArtifact {
                    keyword_fields: vec![EncodeStageKeywordField {
                        field: "memory_text".into(),
                        terms: vec!["niraj".into(), "brain".into(), "works".into()],
                    }],
                    graph: Some(EncodeStageGraph {
                        nodes: vec![
                            EncodeGraphNode {
                                id: EID,
                                name: Some("niraj".into()),
                                kind: "entity".into(),
                                type_qname: "org:person".into(),
                            },
                            EncodeGraphNode {
                                id: mid().to_be_bytes(),
                                name: Some("brain".into()),
                                kind: "entity".into(),
                                type_qname: "org:project".into(),
                            },
                        ],
                        edges: vec![EncodeGraphEdge {
                            source: EID,
                            target: mid().to_be_bytes(),
                            predicate: "org:works_on".into(),
                            kind: "statement".into(),
                            confidence: 0.9,
                            event_at_unix_nanos: Some(EVENT_AT),
                            polarity: None,
                            modality: None,
                        }],
                    }),
                    ..Default::default()
                }),
            },
            EncodeTraceStage {
                name: "auto_edge".into(),
                status: EncodeTraceStageStatus::Timeout,
                latency_us: 0,
                detail: "stage did not complete within the trace wait window".into(),
                artifact: None,
            },
        ],
        artifacts: EncodeTraceArtifacts {
            entities: vec![EncodeTraceEntity {
                id: EID,
                name: Some("brain".into()),
                type_qname: "org:project".into(),
            }],
            statements: vec![EncodeTraceStatement {
                id: mid().to_be_bytes(),
                subject_name: Some("niraj".into()),
                predicate: "org:works_on".into(),
                object_name: Some("brain".into()),
                confidence: 0.9,
                event_at_unix_nanos: Some(EVENT_AT),
            }],
            relations: vec![EncodeTraceRelation {
                source_name: Some("niraj".into()),
                predicate: "org:member_of".into(),
                target_name: Some("arc-labs".into()),
                polarity: Polarity::Denied,
                modality: Modality::Hypothetical,
            }],
            indexes: vec![
                EncodeTraceIndex {
                    name: "memory_hnsw".into(),
                    status: EncodeTraceStageStatus::Ok,
                },
                EncodeTraceIndex {
                    name: "memory_text".into(),
                    status: EncodeTraceStageStatus::Ok,
                },
                EncodeTraceIndex {
                    name: "statement_text".into(),
                    status: EncodeTraceStageStatus::Ok,
                },
            ],
            dedup: EncodeTraceDedup {
                was_deduplicated: false,
                matched_memory_id: None,
            },
        },
        total_latency_us: 44_010,
    });
    resp
}

fn sample_statement_create() -> StatementCreateRequest {
    StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject: EID,
        predicate: "org:works_on".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text("brain".into())),
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes()]),
        extractor_id: 0,
        valid_from_unix_nanos: 1_700_000_000_000_000_000,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 1,
        session_id: 7,
        act_as: None,
    }
}

fn sample_relation_create() -> RelationCreateRequest {
    RelationCreateRequest {
        relation_type: "org:mentors".into(),
        definition: None,
        from_entity: EID,
        to_entity: SPACE,
        properties_blob: Vec::new(),
        evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes()]),
        extractor_id: 0,
        confidence: 0.9,
        valid_from_unix_nanos: 1_700_000_000_000_000_000,
        valid_to_unix_nanos: 0,
        session_id: 9,
        act_as: None,
    }
}

fn sample_entity_view() -> EntityView {
    EntityView {
        entity_id: EID,
        entity_type_id: 1,
        kind: Some("person".into()),
        canonical_name: Some("Ada".into()),
        normalized_name: Some("ada".into()),
        aliases: vec!["Ada L.".into()],
        attributes_blob: b"role=engineer".to_vec(),
        mention_count: 3,
        created_at_unix_nanos: Some(1_700_000_000_000_000_000),
        updated_at_unix_nanos: Some(1_700_000_001_000_000_000),
        merged_into: [0u8; 16],
        embedding_version: 1,
        flags: 0,
    }
}

fn sample_entity_get() -> EntityGetResponse {
    EntityGetResponse {
        entity: sample_entity_view(),
        resolved_from: vec![[7u8; 16], [8u8; 16]],
        duplicate_candidates: vec![[9u8; 16]],
    }
}

fn sample_entity_list() -> EntityListResponseFrame {
    EntityListResponseFrame {
        items: vec![EntityListItem {
            entity: sample_entity_view(),
        }],
        next_cursor: Vec::new(),
        cumulative_count: 1,
        is_final: true,
    }
}

fn sample_entity_resolve() -> EntityResolveResponse {
    EntityResolveResponse {
        outcome: ResolutionOutcomeWire::Resolved,
        tier: 2,
        confidence: 0.95,
        resolved_entity: EID,
        candidate_ids: Vec::new(),
        audit_id: [0u8; 16],
    }
}

fn sample_statement_view() -> StatementView {
    StatementView {
        statement_id: RID,
        kind: StatementKindWire::Fact,
        subject: EID,
        subject_pending_audit_id: [0u8; 16],
        predicate: "org:works_on".into(),
        object: StatementObjectWire::Value(StatementValueWire::Text("brain".into())),
        subject_caption: Default::default(),
        object_caption: Default::default(),
        polarity: brain_core::nodes::Polarity::Positive,
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes()]),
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
        chain_root: RID,
        tombstoned: false,
        tombstoned_at_unix_nanos: 0,
        tombstone_reason: 0,
        flags: 0,
        is_stateful: false,
        state: ClaimStateWire::Current,
    }
}

fn sample_statement_get() -> StatementGetResponse {
    StatementGetResponse {
        statement: sample_statement_view(),
        returned_via_supersession: false,
    }
}

fn sample_statement_list() -> StatementListResponseFrame {
    StatementListResponseFrame {
        items: vec![sample_statement_view()],
        next_cursor: Vec::new(),
        cumulative_count: 1,
        is_final: true,
    }
}

/// A relation's identity; with an assertion, the assertion of
/// `INSPECT_MEMORY` that projected it, else one directly written memory.
fn sample_typed_relation_identity(
    relation_id: [u8; 16],
    relation_type: &str,
    assertion_id: Option<AssertionId>,
) -> RelationIdentity {
    let memory_id = match assertion_id {
        Some(_) => INSPECT_MEMORY.raw(),
        None => mid(),
    };
    RelationIdentity {
        relation_id,
        relation_type: relation_type.into(),
        open_label: None,
        symmetric: false,
        evidence: RelationEvidence {
            assertion_times: Vec::new(),
            count: 1,
            sources: vec![RelationSource {
                memory_id,
                assertion_id,
            }],
        },
    }
}

fn sample_relation_origin() -> AssertionId {
    DerivationKey::new(INSPECT_MEMORY, DerivationGeneration::new(3).unwrap())
        .unwrap()
        .assertion_id(1)
}

/// A `brain:related_to` edge projected by two assertions of two memories: a
/// qualifier role, its canonical predicate, and a third memory beyond the
/// listed sources.
fn sample_projected_relation_identity() -> RelationIdentity {
    RelationIdentity {
        relation_id: [0x6b; 16],
        relation_type: "brain:related_to".into(),
        open_label: Some(Box::new(
            OpenRelationLabel::projected(
                "collaborate".into(),
                "work together on a shared effort".into(),
                RelationRole::new(GenericRelationSlot::Qualifier, Some("project".into())).unwrap(),
                brain_core::PredicateId::from(17),
            )
            .unwrap(),
        )),
        symmetric: false,
        evidence: RelationEvidence {
            assertion_times: Vec::new(),
            count: 3,
            sources: vec![
                RelationSource {
                    memory_id: INSPECT_MEMORY.raw(),
                    assertion_id: Some(sample_relation_origin()),
                },
                RelationSource {
                    memory_id: mid(),
                    assertion_id: None,
                },
            ],
        },
    }
}

fn sample_relation_view() -> RelationView {
    RelationView {
        identity: sample_typed_relation_identity(RID, "org:mentors", None),
        chain_root: RID,
        polarity: AssertionPolarity::Positive,
        modality: AssertionModality::Actual,
        recurrence: Recurrence::Single,
        from_entity: EID,
        to_entity: SPACE,
        from_caption: Default::default(),
        to_caption: Default::default(),
        properties_blob: Vec::new(),
        extractor_id: 0,
        extracted_at_unix_nanos: 1_700_000_000_000_000_000,
        confidence: 0.9,
        valid_from_unix_nanos: 1_700_000_000_000_000_000,
        valid_to_unix_nanos: 0,
        version: 1,
        superseded_by: [0u8; 16],
        supersedes: [0u8; 16],
        tombstoned: false,
        tombstoned_at_unix_nanos: 0,
    }
}

fn sample_relation_list() -> RelationListFromResponseFrame {
    RelationListFromResponseFrame {
        items: vec![
            sample_relation_view(),
            RelationView {
                identity: sample_projected_relation_identity(),
                polarity: AssertionPolarity::Negative,
                modality: AssertionModality::Scheduled,
                recurrence: Recurrence::Recurring,
                ..sample_relation_view()
            },
        ],
        next_cursor: Vec::new(),
        cumulative_count: 2,
        is_final: true,
    }
}

fn sample_plan() -> PlanResponseFrame {
    PlanResponseFrame {
        steps: vec![PlanStep {
            step_index: 0,
            memory_id: mid(),
            text: "first step".into(),
            transition_kind: TransitionKind::Causal,
            confidence: 0.8,
            estimated_distance_to_goal: 0.5,
        }],
        is_final: true,
        plan_status: Some(PlanStatus::GoalReached),
        trace: None,
    }
}

fn sample_reason() -> ReasonResponseFrame {
    ReasonResponseFrame {
        inferences: vec![InferenceStep {
            step_index: 0,
            claim: "the sky is blue".into(),
            supporting_memories: vec![mid()],
            contradicting_memories: Vec::new(),
            confidence: 0.85,
            inference_kind: InferenceKind::EvidenceAccumulation,
        }],
        is_final: true,
        reason_status: Some(ReasonStatus::Complete),
        trace: None,
    }
}

/// Final frame of a `trace = true` PLAN: carries a populated `PlanTrace`
/// with the full bidirectional-BFS visited map (both directions) and every
/// meeting point found, including the one dropped by the `max_paths` cap.
fn sample_plan_trace() -> PlanResponseFrame {
    let mut resp = sample_plan();
    resp.trace = Some(PlanTrace {
        explored: vec![
            PlanTraceNode {
                memory_id: mid(),
                text: "origin: the trip begins in paris".into(),
                direction: PlanTraceDirection::Forward,
                depth: 0,
                parent_edge: None,
                alignment_score: None,
            },
            PlanTraceNode {
                memory_id: mid(),
                text: "destination: the trip ends in rome".into(),
                direction: PlanTraceDirection::Backward,
                depth: 1,
                parent_edge: Some(mid()),
                alignment_score: Some(0.62),
            },
        ],
        meeting_points: vec![
            PlanTraceMeetingPoint {
                memory_id: mid(),
                text: "layover in milan connects both legs".into(),
                included_in_result: true,
            },
            PlanTraceMeetingPoint {
                memory_id: mid(),
                text: "layover in zurich, discarded by the max_paths cap".into(),
                included_in_result: false,
            },
        ],
    });
    resp
}

/// Final frame of a `trace = true` REASON: carries a populated
/// `ReasonTrace` un-collapsing the base candidate set, the outward evidence
/// walk's considered/dropped edges, the per-item score breakdown, and the
/// centroid computation outcome.
fn sample_reason_trace() -> ReasonResponseFrame {
    let mut resp = sample_reason();
    resp.trace = Some(ReasonTrace {
        base: ReasonTraceBase {
            candidates: vec![ReasonTraceCandidate {
                memory_id: mid(),
                text: "the sky is blue".into(),
                score: 0.9,
            }],
            undetermined: vec![mid()],
            unrelated: vec![mid(), mid()],
        },
        walk: ReasonTraceWalk {
            considered: vec![ReasonTraceEdgeCandidate {
                memory_id: mid(),
                text: "the sky turned dark before the storm".into(),
                edge_kind: EdgeKindWire::Caused,
                depth: 1,
                from_memory_id: mid(),
                raw_score: 0.7,
            }],
            dropped_by_edge_kind: Vec::new(),
            dropped_by_tombstone: vec![ReasonTraceIdWithText {
                memory_id: mid(),
                text: "the sky was blue yesterday, later retracted".into(),
            }],
            dropped_by_visited: Vec::new(),
            dropped_by_confidence: vec![ReasonTraceScoredId {
                memory_id: mid(),
                text: "some clouds were visible in the distance".into(),
                score: 0.2,
            }],
            dropped_by_max_supporting: Vec::new(),
            dropped_by_max_contradicting: vec![ReasonTraceIdWithText {
                memory_id: mid(),
                text: "the sky is actually green, per one outlier report".into(),
            }],
        },
        scoring: vec![ReasonTraceScoreBreakdown {
            memory_id: mid(),
            text: "the sky is blue".into(),
            base_similarity: 0.9,
            decay: 0.95,
            weight_product: 1.0,
            alignment: 0.8,
            analogical_fit: 1.15,
            final_score: 0.7866,
        }],
        centroid: ReasonTraceCentroid {
            computed: false,
            skipped_reason: Some("singleton base".into()),
        },
    });
    resp
}

fn sample_link() -> LinkResponse {
    LinkResponse {
        source: mid(),
        target: mid(),
        kind: EdgeKindWire::Caused,
        weight: 0.9,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        already_existed: false,
    }
}

fn sample_get_capabilities() -> GetCapabilitiesResponse {
    GetCapabilitiesResponse {
        capabilities: Capabilities {
            rerank: true,
            llm_extractor: false,
            classifier_extractor: true,
            pattern_extractor: true,
            schema_namespaces: vec!["org".into()],
            vector_dim: 384,
        },
    }
}

fn sample_entity_type_list() -> EntityTypeListResponseFrame {
    EntityTypeListResponseFrame {
        items: vec![
            EntityTypeListItem {
                entity_type_id: 1,
                type_qname: "org:Person".into(),
                declared: true,
                created_at_unix_nanos: 1_700_000_000_000_000_000,
            },
            EntityTypeListItem {
                entity_type_id: 34,
                type_qname: "org:Device".into(),
                declared: false,
                created_at_unix_nanos: 1_700_000_000_000_000_001,
            },
        ],
        next_cursor: b"Device".to_vec(),
    }
}

fn sample_extractor_list() -> ExtractorListResponseFrame {
    ExtractorListResponseFrame {
        items: vec![ExtractorListItem {
            extractor_id: 7,
            namespace: "org".into(),
            name: "org.default".into(),
            kind: 2,
            schema_version: 1,
            created_at_unix_nanos: 1_700_000_000_000_000_000,
        }],
        next_cursor: Vec::new(),
    }
}

fn sample_memory_inspect_request() -> MemoryInspectRequest {
    MemoryInspectRequest {
        limit: None,
        cursors: Default::default(),
        trace: false,
        memory_id: mid(),
        section_limit: Some(50),
        as_of: None,
        include: vec![brain_protocol::MemoryInspectInclude::Vector],
        act_as: None,
    }
}

fn inspect_cursor(collection: InspectCollection) -> InspectCursor {
    InspectCursor::new(collection, 1, [0x31; 16], [0x42; 16]).unwrap()
}

fn sample_memory_inspect_page_request() -> MemoryInspectRequest {
    MemoryInspectRequest {
        trace: true,
        limit: Some(2),
        cursors: Some(Box::new(InspectCursors {
            assertions: Some(inspect_cursor(InspectCollection::Assertions)),
            compose_outcomes: Some(inspect_cursor(InspectCollection::ComposeOutcomes)),
            ..Default::default()
        })),
        ..sample_memory_inspect_request()
    }
}

fn sample_assertion_inspect(assertions: Vec<Assertion>) -> AssertionInspectView {
    let key = DerivationKey::new(INSPECT_MEMORY, DerivationGeneration::new(5).unwrap()).unwrap();
    let compose = assertions.iter().map(|assertion| ComposeReceiptRow {
        ordinal: assertion.id(),
        outcome: ComposeDisposition::Decoded,
    });
    let admit = assertions.iter().map(|assertion| AdmitReceiptRow {
        ordinal: assertion.id(),
        disposition: AdmissionDisposition::Admitted(key.assertion_id(assertion.id())),
    });
    // Ops log "the standby generator tripped": the first fact's subject is
    // kept open under its description.
    let opened = assertions.first().map(|assertion| OpenedRole {
        ordinal: assertion.id(),
        opening: RoleOpening::new(
            "facts[0].roles[0]".parse().unwrap(),
            StructuralSlot::Subject,
            ReferenceLabel::Described,
            Some(ReferentKeyKind::Description),
            RefusedWords::exact("standby generator"),
            PlacementFailure::NoIdentity,
        ),
    });
    let compose_rows = ComposeRows::new(Vec::new(), Vec::new(), compose.collect())
        .unwrap()
        .with_opened(opened.into_iter().collect())
        .unwrap();
    let receipt = DerivationReceipt::new(
        StageState::Completed(DetectFindings::new(Vec::new()).unwrap()),
        StageState::Completed(compose_rows),
        StageState::Completed(AdmitRows::new(admit.collect(), Vec::new(), Vec::new()).unwrap()),
    )
    .unwrap();
    let set = AssertionSetRows::new(key, 2, STORED_SCHEMA_GENERATION, assertions, receipt).unwrap();
    let rows: Vec<_> = set.rows().map(AssertionInspectRow::from).collect();
    let total = rows.len() as u32;
    let StageState::Completed(compose) = set.receipt().compose() else {
        unreachable!("fixture composition completed");
    };
    let StageState::Completed(admit) = set.receipt().admit() else {
        unreachable!("fixture admission completed");
    };
    let receipt = DerivationReceiptView {
        schema_generation_id: set.schema_generation_id(),
        detect: DetectReceiptView::Completed {
            findings: InspectPage::new(Vec::new(), 0, None).unwrap(),
        },
        compose: ComposeReceiptView::Completed {
            used: InspectPage::new(Vec::new(), 0, None).unwrap(),
            unused: InspectPage::new(Vec::new(), 0, None).unwrap(),
            outcomes: InspectPage::new(
                compose
                    .outcomes()
                    .iter()
                    .map(|row| ComposeReceiptRowView {
                        ordinal: row.ordinal,
                        outcome: row.outcome.clone(),
                        time_path: None,
                    })
                    .collect(),
                total,
                None,
            )
            .unwrap(),
            opened: ReceiptRows::<OpenedRoleView>::opened(
                compose.opened(),
                DERIVATION_RECEIPT_MAX_ROWS,
            ),
        },
        admit: AdmitReceiptView::Completed {
            outcomes: InspectPage::new(
                admit
                    .outcomes()
                    .iter()
                    .map(|row| AdmitReceiptRowView {
                        ordinal: row.ordinal,
                        disposition: row.disposition,
                    })
                    .collect(),
                total,
                None,
            )
            .unwrap(),
            downgrades: InspectPage::new(Vec::new(), 0, None).unwrap(),
            diagnostics: InspectPage::new(Vec::new(), 0, None).unwrap(),
        },
    };
    AssertionInspectView {
        assertions: InspectPage::new(rows, total, None).unwrap(),
        receipt: Some(receipt),
    }
}

fn sample_memory_inspect_response() -> MemoryInspectResponse {
    let assertion = Assertion::new(
        AssertionParts {
            id: 1,
            text: INSPECT_FACT.into(),
            span: Span::new(0, INSPECT_TEXT.len() as u32).unwrap(),
            kind: AssertionKind::State,
            predicate: Some(
                AssertionPredicate::new(
                    "work".into(),
                    "perform work".into(),
                    Some("works".into()),
                    Some(Span::new(6, 11).unwrap()),
                    "en".into(),
                    PredicateResolution::Open,
                    INSPECT_TEXT,
                )
                .unwrap(),
            ),
            roles: vec![Role::Subject(CitedValue {
                value: Value::Entity {
                    id: EntityId::from_bytes(EID),
                    text: Some("niraj".into()),
                    open_type: None,
                },
                citation: Citation::Span(Span::new(0, 5).unwrap()),
                schema_role: None,
                reference: Some(
                    RoleReference::new(
                        Some(Span::new(0, 5).unwrap()),
                        ReferenceLabel::Named,
                        ReferenceResolution::Composer,
                    )
                    .unwrap(),
                ),
            })],
            circumstances: Vec::new(),
            polarity: AssertionPolarity::Positive,
            modality: AssertionModality::Actual,
            recurrence: Recurrence::Single,
            property: None,
            attribution: Vec::new(),
            links: Vec::new(),
            nested: false,
            schema_generation: STORED_SCHEMA_GENERATION,
            fallback: Fallback::Open,
        },
        INSPECT_TEXT,
    )
    .unwrap();
    MemoryInspectResponse {
        diagnostics: None,
        source_context: Some(sample_source_context(INSPECT_TEXT)),
        assertion_inspect: Some(sample_assertion_inspect(vec![assertion])),
        memory_id: INSPECT_MEMORY.raw(),
        text: INSPECT_TEXT.into(),
        artifact: EncodeStageArtifact {
            receipt: None,
            vector: vec![0.1, -0.2, 0.3, 0.4],
            record: Some(EncodeStageRecord {
                memory_id: INSPECT_MEMORY.raw(),
                kind: 0,
                salience: 0.5,
                ingested_at: INGESTED_AT,
                created_at: Some(civil_created_at()),
                vector_dim: 384,
                text_len: INSPECT_TEXT.len() as u32,
                lsn: 42,
            }),
            keyword_fields: vec![EncodeStageKeywordField {
                field: "memory_text".into(),
                terms: vec!["niraj".into(), "brain".into(), "works".into()],
            }],
            graph: Some(EncodeStageGraph {
                nodes: vec![EncodeGraphNode {
                    id: EID,
                    name: Some("niraj".into()),
                    kind: "entity".into(),
                    type_qname: "org:person".into(),
                }],
                edges: vec![EncodeGraphEdge {
                    source: EID,
                    target: INSPECT_MEMORY.to_be_bytes(),
                    predicate: "org:works_on".into(),
                    kind: "statement".into(),
                    confidence: 0.9,
                    // Left undated on purpose: this fixture pins the
                    // omitted-key encoding of an event-less edge, the
                    // counterpart to the dated edge in `resp_encode_trace`.
                    event_at_unix_nanos: None,
                    polarity: None,
                    modality: None,
                }],
            }),
        },
        // Two edges, one per direction, so the golden pins both discriminants
        // and the omitted-annotation encoding. `artifact.graph` above is the
        // extractor's write-time view; these are the LINK-asserted edges, and
        // the fixture carries both to keep them visibly distinct.
        links: MemoryInspectSection {
            rows: vec![
                MemoryEdgeWire {
                    kind: EdgeKindWire::Caused,
                    direction: EdgeDirectionWire::Outgoing,
                    peer: mid(),
                    weight: 1.0,
                    created_at_unix_nanos: 1_700_000_000_000_000_000,
                    annotation: None,
                },
                MemoryEdgeWire {
                    kind: EdgeKindWire::Supports,
                    direction: EdgeDirectionWire::Incoming,
                    peer: mid(),
                    weight: 0.5,
                    created_at_unix_nanos: 1_700_000_000_000_000_001,
                    annotation: Some("manually asserted".into()),
                },
            ],
            total: Some(2),
            truncated: false,
        },
        statements: None,
        entities: None,
        relations: None,
        questions: Some(MemoryInspectSection {
            rows: vec![InspectQuestionWire {
                ordinal: 0,
                text: "What does niraj work on?".into(),
                source: MatchedQuestionSourceWire::Hyde,
                answer_range: None,
            }],
            total: Some(1),
            truncated: false,
        }),
        keywords: None,
        indexing: None,
        exchange: None,
        pending: vec![
            MemoryInspectSectionName::Statements,
            MemoryInspectSectionName::Entities,
            MemoryInspectSectionName::Relations,
            MemoryInspectSectionName::Keywords,
            MemoryInspectSectionName::Indexing,
            MemoryInspectSectionName::Exchange,
        ],
    }
}

fn sample_memory_list_request() -> MemoryListRequest {
    MemoryListRequest {
        sort: MemoryListSortWire::Created,
        dir: MemoryListDirWire::Desc,
        limit: 50,
        // Non-empty on purpose: `cursor` is `Vec<u8>` (no `serde_bytes`), so
        // it must encode as a CBOR array of ints, not a byte string. The
        // byte values straddle the CBOR 1-byte/2-byte int boundary (>= 24)
        // so the array encoding is unmistakably distinct from a byte string.
        cursor: vec![0x2a, 0x00, 0xff, 0x18, 0x7b],
        kinds: vec![MemoryKindWire::Episodic],
        q: None,
        state: Default::default(),
        pipeline: None,
        speaker: None,
        entity: None,
        session: None,
        ids: Vec::new(),
        ingested_from: None,
        ingested_to: None,
        act_as: None,
    }
}

fn sample_memory_list_response() -> MemoryListResponseFrame {
    let memory = MemoryListItem {
        source: None,
        memory_id: u128::from_be_bytes(EID),
        space_id: SPACE,
        session_id: 1,
        session_ordinal: None,
        speaker: None,
        text: "the sky is blue".into(),
        kind: 0,
        lifecycle: MemoryLifecycleWire::Current,
        ingested_at: INGESTED_AT,
        created_at: Some(civil_created_at()),
        salience_now: 0.5,
        salience_initial: 0.5,
        counts: Known::Exact {
            value: MemoryRowCounts {
                statements: 0,
                entities: 2,
                people: 1,
                relations: 0,
                links_in: 0,
                links_out: 0,
            },
        },
        pipeline: MemoryPipelineWire::Unknown {
            reason: UnknownReason::Unavailable,
        },
    };
    let sourced_memory = MemoryListItem {
        memory_id: u128::from_be_bytes(SID),
        text: "clouds scatter sunlight".into(),
        source: Some(MemorySourceWire {
            client_request_id: Some(
                ClientRequestId::try_from("encode-clouds".to_owned()).expect("fixture request id"),
            ),
            key_id: Some(FP),
        }),
        ..memory.clone()
    };
    MemoryListResponseFrame {
        items: vec![
            MemoryListItem {
                lifecycle: MemoryLifecycleWire::Forgotten {
                    forgotten_at: EVENT_AT,
                    restore_until: Some(1_800_000_000_000_000_000),
                },
                ..memory
            },
            sourced_memory,
        ],
        // Non-empty: exercises the `Vec<u8>` array-of-ints encoding on the
        // response side too (a byte-string encoding would mismatch this
        // golden — see `sample_memory_list_request`).
        next_cursor: vec![0x2a, 0x00, 0xff, 0x18, 0x7b],
        total: MemoryListTotalWire::Estimate { value: 37 },
        scanned_through: Some(1_700_000_000_000_000_000),
    }
}

fn sample_graph_fetch_request() -> GraphFetchRequest {
    GraphFetchRequest {
        limit: 200,
        // Non-empty on purpose: `cursor` is `Vec<u8>` (no `serde_bytes`), so
        // it must encode as a CBOR array of ints, not a byte string — same
        // cross-language contract as MEMORY_LIST's cursor.
        cursor: vec![0x2a, 0x00, 0xff, 0x18, 0x7b],
        include_statements: true,
        include_memories: true,
        include_memory_edges: true,
        include_tombstoned: false,
        validity: brain_protocol::ValidityFilterWire::Window {
            from_unix_nanos: Some(EVENT_AT),
            to_unix_nanos: None,
        },
        act_as: None,
    }
}

fn sample_graph_fetch_response() -> GraphFetchResponseFrame {
    const MEM_A: [u8; 16] = MemoryId::pack(7, 43, 2).to_be_bytes();
    const MEM_B: [u8; 16] = MemoryId::pack(7, 44, 1).to_be_bytes();
    GraphFetchResponseFrame {
        nodes: vec![
            GraphNode {
                id: EID,
                kind: 0,
                label: "Sarah Chen".into(),
                type_qname: Some("org:Person".into()),
                entity_kind: Some("person".into()),
                state: None,
            },
            GraphNode {
                id: RID,
                kind: 0,
                label: "Aurora Robotics".into(),
                type_qname: None,
                entity_kind: None,
                state: None,
            },
            GraphNode {
                id: SID,
                kind: 1,
                label: "salary: 120000".into(),
                type_qname: None,
                entity_kind: None,
                state: Some(brain_protocol::shared::enums::ClaimStateWire::Contested),
            },
            GraphNode {
                id: MEM_A,
                kind: 2,
                label: "Sarah Chen works at Aurora Robotics".into(),
                type_qname: None,
                entity_kind: None,
                state: None,
            },
            GraphNode {
                id: MEM_B,
                kind: 2,
                label: "Sarah joined Aurora in March".into(),
                type_qname: None,
                entity_kind: None,
                state: None,
            },
        ],
        edges: vec![
            GraphEdge {
                from_id: EID,
                to_id: RID,
                kind: 1,
                label: "works_at".into(),
                statement: Some(brain_protocol::GraphStatementRef {
                    statement_id: [0x6b; 16],
                    predicate: "brain:works_at--0a1b2c3d4e5f6071".into(),
                    state: brain_protocol::shared::enums::ClaimStateWire::Current,
                    polarity: brain_core::nodes::Polarity::Positive,
                }),
                relation: None,
                polarity: None,
                modality: None,
                recurrence: None,
            },
            GraphEdge {
                from_id: EID,
                to_id: SID,
                kind: 2,
                label: "salary".into(),
                statement: Some(brain_protocol::GraphStatementRef {
                    statement_id: SID,
                    predicate: "brain:salary--1a2b3c4d5e6f7081".into(),
                    state: brain_protocol::shared::enums::ClaimStateWire::Contested,
                    polarity: brain_core::nodes::Polarity::Positive,
                }),
                relation: None,
                polarity: None,
                modality: None,
                recurrence: None,
            },
            GraphEdge {
                from_id: EID,
                to_id: RID,
                kind: 0,
                label: "brain:works_at".into(),
                statement: None,
                relation: Some(sample_typed_relation_identity(
                    [0x5a; 16],
                    "brain:works_at",
                    Some(sample_relation_origin()),
                )),
                polarity: Some(AssertionPolarity::Negative),
                modality: Some(AssertionModality::Scheduled),
                recurrence: Some(Recurrence::Single),
            },
            GraphEdge {
                from_id: EID,
                to_id: RID,
                kind: 0,
                label: "collaborate".into(),
                statement: None,
                relation: Some(sample_projected_relation_identity()),
                polarity: Some(AssertionPolarity::Positive),
                modality: Some(AssertionModality::Actual),
                recurrence: Some(Recurrence::Recurring),
            },
            GraphEdge {
                from_id: MEM_A,
                to_id: EID,
                kind: 3,
                label: String::new(),
                statement: None,
                relation: None,
                polarity: None,
                modality: None,
                recurrence: None,
            },
            // Memory↔memory builtin edges: one symmetric (SimilarTo = 7),
            // one directional (FollowedBy = 5). The kind byte alone tells
            // them apart — there is no companion field.
            GraphEdge {
                from_id: MEM_A,
                to_id: MEM_B,
                kind: 7,
                label: "similar_to".into(),
                statement: None,
                relation: None,
                polarity: None,
                modality: None,
                recurrence: None,
            },
            GraphEdge {
                from_id: MEM_A,
                to_id: MEM_B,
                kind: 5,
                label: "followed_by".into(),
                statement: None,
                relation: None,
                polarity: None,
                modality: None,
                recurrence: None,
            },
        ],
        // Non-empty: exercises the `Vec<u8>` array-of-ints cursor on the
        // response side too.
        next_cursor: vec![0x2a, 0x00, 0xff, 0x18, 0x7b],
        is_final: true,
    }
}

fn sample_subscribe_event() -> SubscriptionEvent {
    SubscriptionEvent {
        event_type: EventType::Encoded,
        memory_id: Some(mid()),
        session_id: 1,
        text: "the sky is blue".into(),
        kind: MemoryKindWire::Episodic,
        salience: 0.5,
        timestamp_unix_nanos: 1_700_000_000_000_000_000,
        lsn: 42,
        graph_payload: None,
        edge_payload: None,
        journal: None,
    }
}

// ---------------------------------------------------------------------------
// The corpus
// ---------------------------------------------------------------------------

fn single_read_cases() -> Vec<Case> {
    use brain_protocol::{
        MemoryGetRequest, MemoryGetResponse, MemoryPipelineCauseWire, MemoryPipelineDetailWire,
        MemoryPipelineStageRecordWire, MemoryPipelineStageStateWire, MemoryPipelineStageWire,
        MemorySimilarItem, MemorySimilarRequest, MemorySimilarResponse, MemorySpeakersRequest,
        MemorySpeakersResponse, SessionGetRequest,
    };

    let act_as = Some(ActAs {
        namespace: "tenant".into(),
        space: SPACE_STR.into(),
        subject: "reader".into(),
        grant: 2,
    });
    let memory = sample_memory_list_response().items.remove(1);
    let get = MemoryGetRequest {
        memory_id: memory.memory_id,
        act_as: act_as.clone(),
    };
    let session = SessionGetRequest {
        session_id: (1 << 53) + 1,
        act_as: act_as.clone(),
    };
    let similar = MemorySimilarRequest {
        memory_id: u128::from_be_bytes(EID),
        limit: Some(2),
        min_score: Some(0.5),
        same_speaker: true,
        act_as: act_as.clone(),
    };
    let speakers = MemorySpeakersRequest {
        limit: 2,
        cursor: vec![0x5A; 32],
        act_as,
    };
    let speaker_page = MemorySpeakersResponse {
        speakers: vec!["Ada Lovelace".into(), "Grace Hopper".into()],
        next_cursor: vec![0x6B; 32],
    };
    let detail = MemoryGetResponse {
        text_len: memory.text.len() as u32,
        memory: memory.clone(),
        lsn: 42,
        stored_at: EVENT_AT,
        supersedes: None,
        superseded_by: None,
        pipeline: Known::Exact {
            value: MemoryPipelineDetailWire {
                settled: false,
                halted: true,
                stages: vec![
                    MemoryPipelineStageRecordWire {
                        stage: MemoryPipelineStageWire::Extraction,
                        state: MemoryPipelineStageStateWire::Failed {
                            cause: MemoryPipelineCauseWire::RetryExhausted,
                        },
                        attempt: 2,
                        at: Some(EVENT_AT),
                        queued_at: None,
                    },
                    MemoryPipelineStageRecordWire {
                        stage: MemoryPipelineStageWire::EntityResolution,
                        state: MemoryPipelineStageStateWire::Skipped,
                        attempt: 1,
                        at: Some(EVENT_AT),
                        queued_at: None,
                    },
                ],
            },
        },
    };
    let view = SessionView {
        session_id: session.session_id,
        created_at_unix_nanos: EVENT_AT,
        last_active_unix_nanos: EVENT_AT + 1,
        title: Some("Review".into()),
        memory_count: 3,
    };
    let peers = MemorySimilarResponse {
        items: vec![MemorySimilarItem {
            memory,
            score: 0.75,
        }],
        incomplete: false,
    };
    vec![
        req_case("req_memory_get", RequestBody::MemoryGet(get.clone()), &get),
        req_case(
            "req_session_get",
            RequestBody::SessionGet(session.clone()),
            &session,
        ),
        req_case(
            "req_memory_similar",
            RequestBody::MemorySimilar(similar.clone()),
            &similar,
        ),
        resp_case(
            "resp_memory_get",
            ResponseBody::MemoryGet(detail.clone()),
            &detail,
        ),
        resp_case(
            "resp_session_get",
            ResponseBody::SessionGet(view.clone()),
            &view,
        ),
        resp_case(
            "resp_memory_similar",
            ResponseBody::MemorySimilar(peers.clone()),
            &peers,
        ),
        req_case(
            "req_memory_speakers",
            RequestBody::MemorySpeakers(speakers.clone()),
            &speakers,
        ),
        resp_case(
            "resp_memory_speakers",
            ResponseBody::MemorySpeakers(speaker_page.clone()),
            &speaker_page,
        ),
    ]
}

fn lifecycle_request_envelope(opcode: Opcode, client_request_id: &str) -> RequestEnvelope {
    let mut envelope = request_envelope(opcode).expect("operation envelope");
    envelope.client_request_id =
        Some(ClientRequestId::try_from(client_request_id.to_owned()).expect("fixture request id"));
    envelope
}

const LIFECYCLE_MEMORY_ID: u128 = brain_core::MemoryId::pack(7, 42, 1).raw();

fn memory_lifecycle_cases() -> Vec<Case> {
    use brain_protocol::{
        ForgetMode, ForgottenEvent, LaggedEvent, LifecycleEvent, LifecycleFailureCause,
        LifecycleStage, LifecycleState, LiveLaggedEvent, MemoryHistoryEntry, MemoryHistoryKind,
        MemoryHistoryRequest, MemoryHistoryResponse, MemoryRelatedGroup, MemoryRelatedGroupKind,
        MemoryRelatedItem, MemoryRelatedRequest, MemoryRelatedResponse, MemorySupersedeRequest,
        MemorySupersedeResponse, ReextractOutcome, ReextractRequest, ReextractResponse,
        RestoreOutcome, RestoreRequest, RestoreResponse, RestoredEvent, SubscriptionCursor,
        SubscriptionJournalEvent, SupersededEvent,
    };

    let memory_id = LIFECYCLE_MEMORY_ID;
    let replacement_id = brain_core::MemoryId::pack(7, 43, 1).raw();
    let cursor = vec![0x2a, 0, 0xff];
    let history = MemoryHistoryRequest {
        memory_id,
        limit: 3,
        cursor: cursor.clone(),
        act_as: None,
    };
    let history_page = MemoryHistoryResponse {
        items: vec![
            MemoryHistoryEntry {
                at: EVENT_AT,
                change: MemoryHistoryKind::FactAdded,
                object_id: Some(SID),
                by_memory: None,
                actor: Some(EID),
                actor_kind: None,
            },
            MemoryHistoryEntry {
                at: EVENT_AT + 1,
                change: MemoryHistoryKind::Superseded,
                object_id: None,
                by_memory: Some(replacement_id),
                actor: None,
                actor_kind: None,
            },
        ],
        next_cursor: vec![0x2b, 0, 0xff],
        truncated_before: Some(EVENT_AT - 1),
    };
    let related = MemoryRelatedRequest {
        memory_id,
        limit: 1,
        group: Some(MemoryRelatedGroupKind::SharedEntity),
        cursor,
        act_as: None,
    };
    let related_page = MemoryRelatedResponse {
        groups: vec![MemoryRelatedGroup {
            group: MemoryRelatedGroupKind::SharedEntity,
            count: 3,
            count_exact: true,
            items: vec![MemoryRelatedItem {
                memory: MemoryListItem {
                    memory_id: replacement_id,
                    ..sample_memory_list_response().items.remove(1)
                },
                via: vec![EID],
            }],
            next_cursor: vec![0x2b, 0, 0xff],
        }],
    };
    let supersede = MemorySupersedeRequest {
        memory_id,
        text: "the sky scatters sunlight".into(),
        session_id: 1,
        source_context: Some(sample_source_context("the sky scatters sunlight")),
        act_as: None,
    };
    let superseded = MemorySupersedeResponse {
        memory_id: replacement_id,
        superseded_id: memory_id,
        lsn: 43,
        pending_stages: vec![StageKind::Extractor],
    };
    let restore = RestoreRequest {
        memory_id,
        act_as: None,
    };
    let restored = RestoreResponse {
        memory_id,
        outcome: RestoreOutcome::Restored,
    };
    let reextract = ReextractRequest {
        memory_id,
        act_as: None,
    };
    let reextracted = ReextractResponse {
        memory_id,
        outcome: ReextractOutcome::Queued,
        write_lsn: 44,
    };
    let event =
        SubscriptionEvent::from_journal(SubscriptionJournalEvent::Superseded(SupersededEvent {
            cursor: SubscriptionCursor {
                generation: SPACE,
                position: 43,
            },
            memory_id,
            superseded_by: replacement_id,
        }));
    let lagged = SubscriptionEvent::from_journal(SubscriptionJournalEvent::Lagged(LaggedEvent {
        cursor: SubscriptionCursor {
            generation: SPACE,
            position: 42,
        },
        first_missed: 41,
        last_missed: 42,
    }));

    let live_lagged =
        SubscriptionEvent::from_journal(SubscriptionJournalEvent::LiveLagged(LiveLaggedEvent {
            cursor: SubscriptionCursor {
                generation: SPACE,
                position: 42,
            },
            missed: 7,
        }));

    let forgotten_event =
        SubscriptionEvent::from_journal(SubscriptionJournalEvent::Forgotten(ForgottenEvent {
            cursor: SubscriptionCursor {
                generation: SPACE,
                position: 44,
            },
            memory_id,
            mode: ForgetMode::Soft,
        }));
    let superseded_event =
        SubscriptionEvent::from_journal(SubscriptionJournalEvent::Superseded(SupersededEvent {
            cursor: SubscriptionCursor {
                generation: SPACE,
                position: 45,
            },
            memory_id,
            superseded_by: replacement_id,
        }));
    let restored_event =
        SubscriptionEvent::from_journal(SubscriptionJournalEvent::Restored(RestoredEvent {
            cursor: SubscriptionCursor {
                generation: SPACE,
                position: 46,
            },
            memory_id,
        }));
    let halted_event =
        SubscriptionEvent::from_journal(SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
            cursor: SubscriptionCursor {
                generation: SPACE,
                position: 47,
            },
            memory_id: Some(memory_id),
            write_lsn: 42,
            member: 0,
            attempt: 1,
            state: LifecycleState::Halted {
                stage: LifecycleStage::Extraction,
                cause: LifecycleFailureCause::RetryExhausted,
            },
        }));

    vec![
        req_case(
            "req_memory_history",
            RequestBody::MemoryHistory(history.clone()),
            &history,
        ),
        resp_case(
            "resp_memory_history",
            ResponseBody::MemoryHistory(history_page.clone()),
            &history_page,
        ),
        req_case(
            "req_memory_related",
            RequestBody::MemoryRelated(related.clone()),
            &related,
        ),
        resp_case(
            "resp_memory_related",
            ResponseBody::MemoryRelated(related_page.clone()),
            &related_page,
        ),
        req_case_with_envelope(
            "req_memory_supersede",
            RequestBody::MemorySupersede(supersede.clone()),
            &supersede,
            Some(lifecycle_request_envelope(
                Opcode::MemorySupersedeReq,
                "supersede-sky",
            )),
        ),
        resp_case(
            "resp_memory_supersede",
            ResponseBody::MemorySupersede(superseded.clone()),
            &superseded,
        ),
        req_case(
            "req_memory_restore",
            RequestBody::Restore(restore.clone()),
            &restore,
        ),
        resp_case(
            "resp_memory_restore",
            ResponseBody::Restore(restored.clone()),
            &restored,
        ),
        req_case(
            "req_memory_reextract",
            RequestBody::Reextract(reextract.clone()),
            &reextract,
        ),
        resp_case(
            "resp_memory_reextract",
            ResponseBody::Reextract(reextracted.clone()),
            &reextracted,
        ),
        resp_case(
            "resp_memory_lifecycle_event",
            ResponseBody::SubscribeEvent(event.clone()),
            &event,
        ),
        resp_case(
            "resp_memory_lagged_event",
            ResponseBody::SubscribeEvent(lagged.clone()),
            &lagged,
        ),
        resp_case(
            "resp_memory_live_lagged_event",
            ResponseBody::SubscribeEvent(live_lagged.clone()),
            &live_lagged,
        ),
        resp_case(
            "resp_memory_forgotten_event",
            ResponseBody::SubscribeEvent(forgotten_event.clone()),
            &forgotten_event,
        ),
        resp_case(
            "resp_memory_superseded_event",
            ResponseBody::SubscribeEvent(superseded_event.clone()),
            &superseded_event,
        ),
        resp_case(
            "resp_memory_restored_event",
            ResponseBody::SubscribeEvent(restored_event.clone()),
            &restored_event,
        ),
        resp_case(
            "resp_memory_halted_event",
            ResponseBody::SubscribeEvent(halted_event.clone()),
            &halted_event,
        ),
    ]
}

fn corpus() -> Vec<Case> {
    let mut cases = Vec::new();

    // ---- Handshake requests ----
    cases.push(req_case(
        "req_hello",
        RequestBody::Hello(sample_hello()),
        &sample_hello(),
    ));
    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(b"opaque-token".to_vec()),
    };
    cases.push(req_case("req_auth", RequestBody::Auth(auth.clone()), &auth));

    // ---- Memory substrate requests ----
    let encode = sample_encode();
    cases.push(req_case_with_envelope(
        "req_encode",
        RequestBody::Encode(encode.clone()),
        &encode,
        Some(lifecycle_request_envelope(Opcode::EncodeReq, "encode-sky")),
    ));
    // ENCODE opting into the synchronous write-analysis trace.
    let encode_trace = EncodeRequest {
        wait: brain_protocol::WaitMode::Derived,
        ..sample_encode()
    };
    cases.push(req_case(
        "req_encode_trace",
        RequestBody::Encode(encode_trace.clone()),
        &encode_trace,
    ));
    // ENCODE opting out of content dedup. `allow_duplicates` is skip-when-false,
    // so this is the only fixture that carries the key on the wire — it pins the
    // opt-out path so an SDK that forgets to emit the flag drifts loudly.
    let encode_allow_dups = EncodeRequest {
        allow_duplicates: true,
        ..sample_encode()
    };
    cases.push(req_case(
        "req_encode_allow_duplicates",
        RequestBody::Encode(encode_allow_dups.clone()),
        &encode_allow_dups,
    ));
    // EncodeVectorDirect's JSON mirror carries the vector field; its wire
    // payload is CBOR (without vector) + a trailing LE-f32 section appended by
    // RequestBody::encode. The mirror documents the full logical value.
    cases.push(req_case(
        "req_encode_vector_direct",
        RequestBody::EncodeVectorDirect(sample_encode_vector_direct()),
        &sample_encode_vector_direct(),
    ));
    let recall = RecallRequest {
        scope: Default::default(),
        trace: true,
        cue_text: "what color is the sky".into(),
        subject_name: "sky".into(),
        max_results: 10,
        confidence_threshold: 0.3,
        session_filter: Some(vec![1]),
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: Some(1_710_000_000_000_000_000),
        kinds: vec![MemoryKindWire::Episodic],
        speaker: Some("Ana".into()),
        entity: Some(EID),
        state: brain_protocol::MemoryListStateWire::Superseded,
        salience_floor: 0.1,
        include_edges: true,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: None,
        want: Some(WantWire::Singular),
        resolved_cell: Some(ResolvedCell {
            subject: EID,
            predicate: "acme:sky_color".into(),
        }),
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    cases.push(req_case(
        "req_recall",
        RequestBody::Recall(recall.clone()),
        &recall,
    ));
    let recall_act_as = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: "what color is the sky".into(),
        subject_name: "sky".into(),
        max_results: 10,
        confidence_threshold: 0.3,
        session_filter: Some(vec![1]),
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id: None,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    cases.push(req_case(
        "req_recall_act_as",
        RequestBody::Recall(recall_act_as.clone()),
        &recall_act_as,
    ));
    let forget = ForgetRequest {
        memory_id: mid(),
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    };
    cases.push(req_case(
        "req_forget",
        RequestBody::Forget(forget.clone()),
        &forget,
    ));
    let forget_act_as = ForgetRequest {
        memory_id: mid(),
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_forget_act_as",
        RequestBody::Forget(forget_act_as.clone()),
        &forget_act_as,
    ));
    cases.push(req_case(
        "req_encode_act_as",
        RequestBody::Encode(sample_encode_act_as()),
        &sample_encode_act_as(),
    ));
    // PLAN on behalf of a tenant — a data-plane read verb that now
    // carries the shared `act_as` selector.
    let plan_act_as = PlanRequest {
        start: PlanState::ByText("origin".into()),
        goal: PlanState::ByText("destination".into()),
        budget: PlanBudget {
            max_steps: 8,
            max_wall_time_ms: 1_000,
            max_branches_explored: 64,
        },
        strategy_hint: None,
        session_filter: None,
        txn_id: None,
        trace: true,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_plan_act_as",
        RequestBody::Plan(plan_act_as.clone()),
        &plan_act_as,
    ));
    // REASON on behalf of a tenant.
    let reason_act_as = ReasonRequest {
        observation: ObservationInput::ByText("the cat sat".into()),
        depth: 3,
        confidence_threshold: 0.5,
        session_filter: None,
        max_inferences: 5,
        budget_wall_time_ms: 1_000,
        txn_id: None,
        trace: true,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_reason_act_as",
        RequestBody::Reason(reason_act_as.clone()),
        &reason_act_as,
    ));

    // ---- Typed-graph requests ----
    let entity_create = EntityCreateRequest {
        entity_type_id: 1,
        canonical_name: "Ada".into(),
        aliases: vec!["Ada L.".into()],
        attributes_blob: b"role=engineer".to_vec(),
        session_id: 0,
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_create",
        RequestBody::EntityCreate(entity_create.clone()),
        &entity_create,
    ));
    // Typed-graph write on behalf of a tenant — proves `act_as` rides
    // the entity-create map when the principal is a multi-tenant gateway.
    let entity_create_act_as = EntityCreateRequest {
        entity_type_id: 1,
        canonical_name: "Ada".into(),
        aliases: vec!["Ada L.".into()],
        attributes_blob: b"role=engineer".to_vec(),
        session_id: 0,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_entity_create_act_as",
        RequestBody::EntityCreate(entity_create_act_as.clone()),
        &entity_create_act_as,
    ));
    cases.push(req_case(
        "req_statement_create",
        RequestBody::StatementCreate(sample_statement_create()),
        &sample_statement_create(),
    ));
    cases.push(req_case(
        "req_relation_create",
        RequestBody::RelationCreate(sample_relation_create()),
        &sample_relation_create(),
    ));
    let open_relation_create = RelationCreateRequest {
        relation_type: "makes room for".into(),
        definition: Some("reserves space for another person".into()),
        ..sample_relation_create()
    };
    cases.push(req_case(
        "req_relation_create_open",
        RequestBody::RelationCreate(open_relation_create.clone()),
        &open_relation_create,
    ));
    let schema_upload = SchemaUploadRequest {
        schema_document: "namespace org\ndefine entity_type Person { attributes {} }\n".into(),
        dry_run: false,
        act_as: None,
        scope: SchemaScope::Namespace,
    };
    cases.push(req_case(
        "req_schema_upload",
        RequestBody::SchemaUpload(schema_upload.clone()),
        &schema_upload,
    ));
    let user_schema_upload = SchemaUploadRequest {
        schema_document: r#"namespace observatory
define entity_type Instrument {
    gliner_label: "observing instrument"
    attributes {}
}
define label_group instruments {
    kind: Entity
    labels: [instrument: "observing instrument" -> Instrument, site: "named observing site"]
}
define predicate calibrated {
    kind: Event
    subject: Entity<Instrument>
    object: Value<text>
    roles: [
        subject: required Entity<Instrument> slot subject,
        object: required text slot object,
        method: optional text slot manner,
        tolerance: optional quantity slot quantity of object,
    ]
}
"#
        .into(),
        dry_run: false,
        act_as: None,
        scope: SchemaScope::Space,
    };
    cases.push(req_case(
        "req_schema_upload_user_labels",
        RequestBody::SchemaUpload(user_schema_upload.clone()),
        &user_schema_upload,
    ));
    let materialize = MaterializeProceduralRequest {
        space_id: SPACE,
        session_filter: Some(vec![7]),
        top_k: 20,
        min_confidence: 0.5,
        categories: vec!["tone".into()],
        act_as: None,
    };
    cases.push(req_case(
        "req_materialize_procedural",
        RequestBody::MaterializeProcedural(materialize.clone()),
        &materialize,
    ));

    // ---- Query introspection (QUERY_EXPLAIN / QUERY_TRACE) ----
    //
    // These two nest a whole QueryRequest, and that struct is where both SDK
    // bugs found in the July audit lived: `session_filter` was missing from all
    // three (the server defaults a missing Option to None, so it failed
    // silently), and `RetrieverWire` was encoded as its discriminant integer
    // rather than the variant-name string serde actually emits.
    //
    // The sample is chosen to pin exactly those two. `session_filter` is
    // populated rather than None, so an SDK that omits the field produces
    // different bytes instead of an accidentally-matching short map. And
    // `retrievers` is Explicit rather than Auto: Auto is a bare string in
    // either encoding, which is precisely why the pre-existing SDK tests using
    // it caught nothing.
    let query = QueryRequest {
        text: "who mentored whom".into(),
        entity_anchor: Some(EID),
        kind_filter: vec![0, 1],
        predicate_filter: vec!["org:works_on".into()],
        session_filter: Some(vec![7, 9]),
        time_filter: Some(TimeRangeWire {
            from_unix_ms: Some(1_700_000_000_000),
            to_unix_ms: None,
        }),
        as_of_record_time_unix_nanos: Some(1_710_000_000_000_000_000),
        confidence_min: Some(0.25),
        include_tombstoned: false,
        include_superseded: true,
        limit: 20,
        retrievers: RetrieverSelectionWire::Explicit(vec![
            RetrieverWire::Semantic,
            RetrieverWire::Graph,
        ]),
        fusion_config: Some(FusionConfigWire {
            k: 60,
            semantic_weight: 0.5,
            lexical_weight: 0.25,
            graph_weight: 0.25,
        }),
    };
    let query_explain = QueryExplainRequest {
        query: query.clone(),
        act_as: None,
    };
    cases.push(req_case(
        "req_query_explain",
        RequestBody::QueryExplain(query_explain.clone()),
        &query_explain,
    ));
    let query_trace = QueryTraceRequest {
        query: query.clone(),
        act_as: None,
    };
    cases.push(req_case(
        "req_query_trace",
        RequestBody::QueryTrace(query_trace.clone()),
        &query_trace,
    ));

    // ---- Memory enumeration (MEMORY_LIST) ----
    cases.push(req_case(
        "req_memory_list",
        RequestBody::MemoryList(sample_memory_list_request()),
        &sample_memory_list_request(),
    ));

    // ---- Per-memory inspection (MEMORY_INSPECT) ----
    cases.push(req_case(
        "req_memory_inspect",
        RequestBody::MemoryInspect(sample_memory_inspect_request()),
        &sample_memory_inspect_request(),
    ));

    cases.push(req_case(
        "req_memory_inspect_page",
        RequestBody::MemoryInspect(sample_memory_inspect_page_request()),
        &sample_memory_inspect_page_request(),
    ));

    // ---- Typed-graph export (GRAPH_FETCH) ----
    cases.push(req_case(
        "req_graph_fetch",
        RequestBody::GraphFetch(sample_graph_fetch_request()),
        &sample_graph_fetch_request(),
    ));

    // ---- Handshake responses ----
    cases.push(resp_case(
        "resp_welcome",
        ResponseBody::Welcome(sample_welcome()),
        &sample_welcome(),
    ));
    // A key bound by name carries that name; the service principal below is
    // minted by storage id, so its space has none and the field is null.
    let auth_ok = AuthOkPayload {
        space_id: SPACE,
        space_name: Some("support".to_string()),
        bound_shard_id: 5,
        permissions: SpacePermissions {
            can_encode: true,
            can_recall: true,
            can_plan: true,
            can_reason: true,
            can_forget: true,
            can_admin: false,
            can_act_as: false,
            can_resolve: false,
        },
        namespace: "acme".to_string(),
        server_time_unix_nanos: 1_700_000_000_000_000_000,
    };
    cases.push(resp_case(
        "resp_auth_ok",
        ResponseBody::AuthOk(auth_ok.clone()),
        &auth_ok,
    ));
    // A trusted service principal that holds the `can_act_as` grant —
    // the edge/gateway identity that fronts many tenants.
    let auth_ok_act_as = AuthOkPayload {
        space_id: SPACE,
        space_name: None,
        bound_shard_id: 5,
        permissions: SpacePermissions {
            can_encode: true,
            can_recall: true,
            can_plan: true,
            can_reason: true,
            can_forget: true,
            can_admin: false,
            can_act_as: true,
            can_resolve: true,
        },
        namespace: "acme".to_string(),
        server_time_unix_nanos: 1_700_000_000_000_000_000,
    };
    cases.push(resp_case(
        "resp_auth_ok_act_as",
        ResponseBody::AuthOk(auth_ok_act_as.clone()),
        &auth_ok_act_as,
    ));

    // ---- Memory substrate responses ----
    cases.push(resp_case(
        "resp_encode",
        ResponseBody::Encode(sample_encode_response()),
        &sample_encode_response(),
    ));
    // Response to a `trace = true` ENCODE: carries the full synchronous
    // write-analysis timeline plus the produced artifacts.
    cases.push(resp_case(
        "resp_encode_trace",
        ResponseBody::Encode(sample_encode_response_trace()),
        &sample_encode_response_trace(),
    ));
    // Ordinary PASSAGES recall with one statement-sourced memory.
    let recalled_memory = MemoryId::pack(7, 43, 2);
    let recalled_text = "Ana likes coffee since yesterday";
    let promoted_assertion = PromotedAssertionView {
        assertion_id: DerivationKey::new(recalled_memory, DerivationGeneration::new(3).unwrap())
            .unwrap()
            .assertion_id(2),
        time: Some(
            PromotedTimeView::new(
                AssertionTimeBounds::new(
                    AssertionTimeBound::Known(TimePoint::Civil(
                        CivilDateTime::new(2022, 11, 10, 0, 0, 0, 0).unwrap(),
                    )),
                    AssertionTimeBound::Known(TimePoint::Civil(
                        CivilDateTime::new(2022, 11, 11, 0, 0, 0, 0).unwrap(),
                    )),
                )
                .unwrap(),
                TimePrecision::Day,
                false,
                Some(Span::new(23, 32).unwrap()),
                None,
                Some(recalled_text),
            )
            .unwrap(),
        ),
    };
    let recall_resp = RecallResponseFrame {
        event_result: None,
        checked_answer: None,
        trace: None,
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
        memories: vec![MemoryResult {
            attachments: Vec::new(),
            speaker: Some("alice".into()),
            memory_id: recalled_memory.raw(),
            text: recalled_text.into(),
            similarity_score: 0.0,
            confidence: 0.0,
            salience_now: 0.0,
            kind: MemoryKindWire::Episodic,
            space_id: SPACE,
            session_id: 1,
            session_ordinal: None,
            lifecycle: MemoryLifecycleWire::Current,
            counts: Known::Unknown {
                reason: UnknownReason::Unavailable,
            },
            pipeline: MemoryPipelineWire::Unknown {
                reason: UnknownReason::Unavailable,
            },
            ingested_at: INGESTED_AT,
            edges: None,
            contributing_retrievers: vec![RetrieverNameWire::Statement],
            exchange: vec![
                brain_protocol::ExchangeMember {
                    attachments: Vec::new(),
                    memory_id: MemoryId::pack(7, 42, 2).raw(),
                    text: "What does Ana like?".into(),
                    created_at: None,
                    promoted_assertion: None,
                    ingested_at: INGESTED_AT - 100_000_000,
                    speaker: Some("Bo".into()),
                    matched: false,
                },
                brain_protocol::ExchangeMember {
                    attachments: Vec::new(),
                    memory_id: recalled_memory.raw(),
                    text: recalled_text.into(),
                    created_at: Some(civil_created_at()),
                    promoted_assertion: Some(promoted_assertion.clone()),
                    ingested_at: INGESTED_AT,
                    speaker: None,
                    matched: true,
                },
            ],
            matched_question: Some(brain_protocol::MatchedQuestion {
                ordinal: 2,
                source: brain_protocol::MatchedQuestionSourceWire::Turn,
                text: "What does Ana like?".into(),
                answer_range: brain_protocol::ops::memory::InspectTextRangeWire {
                    start: 4,
                    end: 10,
                },
            }),
            claims: brain_protocol::HitClaims::new(vec![brain_protocol::HitClaim {
                holder: Some(brain_protocol::EntityRefWire {
                    id: [0x0a; 16],
                    name: Some("Ana".into()),
                    kind: Some("person".into()),
                }),
                subject_text: "Ana".into(),
                relation: brain_protocol::ClaimRelationWire {
                    label: "likes".into(),
                    class: brain_protocol::RelationClassWire::Property(
                        brain_protocol::PropertyCardinalityWire::Many,
                    ),
                },
                value: brain_protocol::ClaimValueWire::Literal {
                    text: "coffee".into(),
                },
                polarity: brain_core::nodes::Polarity::Negative,
                modality: brain_core::nodes::Modality::Actual,
                kind: brain_protocol::ClaimKindWire::State,
                event_at_unix_nanos: Some(7),
                assertion_times: None,
                currency: brain_protocol::ClaimCurrencyWire::Current,
                sources: brain_protocol::ClaimSources::new(
                    1,
                    brain_protocol::Capped::first_of([brain_protocol::ClaimSourceWire {
                        memory_id: recalled_memory.raw(),
                        session_ordinal: None,
                    }]),
                )
                .expect("one listed source"),
            }])
            .expect("one claim"),
            fused_score: 0.0,
            rerank_score: None,
            salience_initial: 0.0,
            lsn: 0,
            flags: 1,
            consolidated_at_unix_nanos: None,
            created_at: Some(civil_created_at()),
            promoted_assertion: Some(promoted_assertion),
            edges_out_count: 0,
            edges_in_count: 0,
            graph: None,
        }],
        sets: brain_protocol::Sets::new(vec![brain_protocol::SetView::new(
            brain_protocol::EntityRefWire {
                id: [0x0a; 16],
                name: Some("Ana".into()),
                kind: Some("person".into()),
            },
            vec![brain_protocol::SetSpanWire {
                readings: vec![brain_protocol::SetReadingWire {
                    label: "drink".into(),
                    kind: brain_protocol::SetReadingKindWire::Class,
                }],
                relaxed: false,
                occurrences: None,
            }],
            vec![brain_protocol::SetMemberWire::new(
                brain_protocol::HitClaim {
                    holder: Some(brain_protocol::EntityRefWire {
                        id: [0x0a; 16],
                        name: Some("Ana".into()),
                        kind: Some("person".into()),
                    }),
                    subject_text: "Ana".into(),
                    relation: brain_protocol::ClaimRelationWire {
                        label: "holds".into(),
                        class: brain_protocol::RelationClassWire::Holding,
                    },
                    value: brain_protocol::ClaimValueWire::Entity {
                        entity: brain_protocol::EntityRefWire {
                            id: [0x0b; 16],
                            name: Some("coffee".into()),
                            kind: Some("thing".into()),
                        },
                        classes: brain_protocol::Capped::new(vec!["drink".into()])
                            .expect("one class"),
                    },
                    polarity: brain_core::nodes::Polarity::Positive,
                    modality: brain_core::nodes::Modality::Intended,
                    kind: brain_protocol::ClaimKindWire::State,
                    event_at_unix_nanos: None,
                    assertion_times: None,
                    currency: brain_protocol::ClaimCurrencyWire::Ended,
                    sources: brain_protocol::ClaimSources::new(
                        4,
                        brain_protocol::Capped::new(
                            [11_u128, 12, 13]
                                .into_iter()
                                .map(|memory_id| brain_protocol::ClaimSourceWire {
                                    memory_id,
                                    session_ordinal: Some(2),
                                })
                                .collect(),
                        )
                        .expect("three listed sources"),
                    )
                    .expect("three of four sources listed"),
                },
                brain_protocol::MemberRoleWire::Object,
                vec![brain_protocol::SetOccurrenceWire {
                    memory_id: recalled_memory.raw(),
                    session_ordinal: Some(2),
                    at_unix_nanos: Some(INGESTED_AT),
                }],
                2,
                brain_protocol::MemberEvidenceWire::Quote {
                    memory_id: recalled_memory.raw(),
                    text: brain_protocol::OccurrenceQuote::new("Ana likes coffee".into())
                        .expect("short quote"),
                },
            )
            .expect("a member quoting its listed occurrence")],
            3,
            Some(brain_protocol::SetTruncationWire::Budget),
        )
        .expect("a budget-truncated set of three members")]),
        paths: Default::default(),
        is_final: true,
        cumulative_count: 1,
        estimated_remaining: Some(0),
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    };
    cases.push(resp_case(
        "resp_recall",
        ResponseBody::Recall(recall_resp.clone()),
        &recall_resp,
    ));
    // The same answer read without the semantic lane: the embedding endpoint
    // had not verified the deployment's vector space.
    let recall_semantic_unavailable = RecallResponseFrame {
        degraded: Some(brain_protocol::ops::memory::RecallDegradedWire::SemanticUnavailable),
        ..recall_resp.clone()
    };
    cases.push(resp_case(
        "resp_recall_semantic_unavailable",
        ResponseBody::Recall(recall_semantic_unavailable.clone()),
        &recall_semantic_unavailable,
    ));
    // The same answer when the semantic lane stopped at the end of its share
    // of the deadline after scoring part of the space.
    let recall_semantic_partial = RecallResponseFrame {
        degraded: Some(brain_protocol::ops::memory::RecallDegradedWire::SemanticPartial),
        ..recall_resp.clone()
    };
    cases.push(resp_case(
        "resp_recall_semantic_partial",
        ResponseBody::Recall(recall_semantic_partial.clone()),
        &recall_semantic_partial,
    ));
    // The same answer when the semantic lane's candidates came from the
    // space's approximate index and were re-scored exactly.
    let recall_semantic_approximate = RecallResponseFrame {
        degraded: Some(brain_protocol::ops::memory::RecallDegradedWire::SemanticApproximate),
        ..recall_resp.clone()
    };
    cases.push(resp_case(
        "resp_recall_semantic_approximate",
        ResponseBody::Recall(recall_semantic_approximate.clone()),
        &recall_semantic_approximate,
    ));
    // The same answer when binding the cue's subject slots stopped at its share
    // of the deadline before every slot was bound.
    let recall_slots_partial = RecallResponseFrame {
        degraded: Some(brain_protocol::ops::memory::RecallDegradedWire::SlotsPartial),
        ..recall_resp.clone()
    };
    cases.push(resp_case(
        "resp_recall_slots_partial",
        ResponseBody::Recall(recall_slots_partial.clone()),
        &recall_slots_partial,
    ));
    // The explicit "nothing": a declared cell whose last current claim was
    // superseded. Read from the cell index, so it is never a retrieval
    // shortfall and is reported as an EMPTY response.
    let recall_empty = RecallResponseFrame {
        event_result: None,
        checked_answer: None,
        trace: None,
        shape: AnswerShapeWire::Empty,
        shape_disposition: ShapeDispositionWire::Honoured,
        empty_reason: Some(EmptyReasonWire::NoCurrentClaim),
        emptied_by_state: Some(ClaimStateWire::Superseded),
        cell: Some(ResolvedCell {
            subject: EID,
            predicate: "acme:sky_color".into(),
        }),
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
        estimated_remaining: Some(0),
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    };
    cases.push(resp_case(
        "resp_recall_empty",
        ResponseBody::Recall(recall_empty.clone()),
        &recall_empty,
    ));
    // Asked SINGULAR, state CONTESTED: the truth state displaces the want,
    // every contesting claim is returned marked contested, and each carries
    // the statement id STATEMENT_RESOLVE_CONFLICT names.
    let recall_contested = RecallResponseFrame {
        event_result: None,
        checked_answer: None,
        trace: None,
        shape: AnswerShapeWire::Contested,
        shape_disposition: ShapeDispositionWire::Displaced,
        empty_reason: None,
        emptied_by_state: None,
        cell: Some(ResolvedCell {
            subject: EID,
            predicate: "acme:sky_color".into(),
        }),
        claims: vec![
            ClaimView {
                statement_id: SID,
                object_label: "blue".into(),
                object_entity_id: None,
                object_value: None,
                state: ClaimStateWire::Contested,
                polarity: brain_core::nodes::Polarity::Positive,
                tier: 1,
                confidence: 0.8,
                valid_from_unix_nanos: 1_710_000_000_000_000_000,
                valid_to_unix_nanos: 0,
                evidence: vec![mid()],
            },
            ClaimView {
                statement_id: FP,
                object_label: "grey".into(),
                object_entity_id: None,
                object_value: None,
                state: ClaimStateWire::Contested,
                polarity: brain_core::nodes::Polarity::Positive,
                tier: 3,
                confidence: 0.6,
                valid_from_unix_nanos: 1_710_000_000_000_000_000,
                valid_to_unix_nanos: 0,
                evidence: vec![mid()],
            },
        ],
        claims_next_cursor: Vec::new(),
        evidence_complete: false,
        relevance: brain_protocol::ops::memory::RecallRelevanceWire::Unjudged,
        premise: None,
        memories: Vec::new(),
        sets: Default::default(),
        paths: Default::default(),
        is_final: true,
        cumulative_count: 0,
        estimated_remaining: Some(0),
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    };
    cases.push(resp_case(
        "resp_recall_contested",
        ResponseBody::Recall(recall_contested.clone()),
        &recall_contested,
    ));
    // Final frame of a `trace = true` recall: carries a populated
    // `RecallTrace` mirroring the read pipeline's per-stage observability.
    let recall_trace_resp = RecallResponseFrame {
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
        memories: recall_resp.memories.clone(),
        sets: Default::default(),
        paths: Default::default(),
        is_final: true,
        cumulative_count: 1,
        estimated_remaining: Some(0),
        trace: Some(Box::new(RecallTrace {
            walk: None,
            occurrence: brain_protocol::ops::memory::RecallTraceOccurrence {
                seeds: 2,
                admissions: 1,
                reached: 3,
                visited: 9,
                cap: Some(brain_protocol::ops::memory::RecallTraceOccurrenceCap::Peers),
                hop: brain_protocol::ops::memory::RecallTraceHop {
                    reads: 4,
                    hubs_skipped: 0,
                    steps_rejected_by_witness: 1,
                    paths: vec![brain_protocol::ops::memory::RecallTraceHopPath {
                        seed: mid(),
                        r1: Some([7; 16]),
                        entity: [8; 16],
                        r2: None,
                        target: mid() + 1,
                        path_score: 0.25,
                        depth: 2,
                        admitted: true,
                    }],
                },
            },
            diagnostics: RecallTraceDiagnostics {
                multihop: None,
                relevance: None,
                omitted_evidence: Vec::new(),
                lexical_terms: vec!["kettl".to_owned()],
                scorer_promotions: vec![RecallTraceScorerPromotion {
                    scorer: "claim:lexical".to_owned(),
                    memory_ids: vec![mid()],
                }],
                scores: vec![RecallTraceScore {
                    memory_id: mid(),
                    before_weight: 0.5,
                    after_weight: Some(0.25),
                    rank_before_diversity: Some(0),
                    rank_after_diversity: Some(1),
                }],
                graph_seed_ids: vec![mid() + 1],
                graph_peer_ids: vec![mid()],
                graph_truncations: 1,
            },
            retrievers: vec![
                RecallTraceRetriever {
                    name: RetrieverNameWire::Semantic,
                    lane: brain_protocol::ops::memory::RecallTraceLane::Semantic,
                    status: RecallTraceRetrieverStatus::Success,
                    status_detail: String::new(),
                    latency_ms: 1.5,
                    candidate_count: 12,
                    candidates: Vec::new(),
                },
                RecallTraceRetriever {
                    name: RetrieverNameWire::Graph,
                    lane: brain_protocol::ops::memory::RecallTraceLane::TypedGraph,
                    status: RecallTraceRetrieverStatus::Skipped,
                    status_detail: "no anchor".into(),
                    latency_ms: 0.0,
                    candidate_count: 0,
                    candidates: Vec::new(),
                },
            ],
            filter_chain: RecallTraceFilterChain {
                before: 13,
                after_salience: 12,
                after_type: 12,
                after_temporal: 10,
                after_confidence: 8,
                after_tombstone: 8,
                after_supersession: 7,
                after_as_of: 7,
                after_summary: 6,
                after_limit: 5,
                dropped_by_salience: vec![RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id: mid(),
                }],
                dropped_by_type: Vec::new(),
                dropped_by_temporal: Vec::new(),
                dropped_by_confidence: Vec::new(),
                dropped_by_tombstone: Vec::new(),
                dropped_by_supersession: vec![RecallTraceDroppedId {
                    kind: RankedItemKindWire::Statement,
                    id: mid(),
                }],
                dropped_by_as_of: vec![RecallTraceDroppedId {
                    kind: RankedItemKindWire::Relation,
                    id: mid(),
                }],
                dropped_by_summary: vec![RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id: mid(),
                }],
                dropped_by_limit: vec![RecallTraceDroppedId {
                    kind: RankedItemKindWire::Memory,
                    id: mid(),
                }],
            },
            rerank: Some(RecallTraceRerank {
                applied: true,
                candidates: 5,
                latency_ms: 2.25,
                before_order: Vec::new(),
                after_order: Vec::new(),
            }),
            total_latency_ms: 4.75,
            plan_micros: None,
            plan_stats_micros: None,
            bind_micros: None,
            fusion: None,
            space_reads: Vec::new(),
            assembly: RecallTraceAssembly {
                graph_only: vec![mid()],
                statement_sourced: vec![RecallTraceStatementSource {
                    memory_id: mid(),
                    statement_id: SID,
                    fused_rank: 3,
                    fused_score: 0.5,
                }],
                projector_dropped: vec![RecallTraceProjectorDrop {
                    item: RecallTraceDroppedId {
                        kind: RankedItemKindWire::Entity,
                        id: mid(),
                    },
                    cause: RecallTraceProjectorDropCause::NotMemoryBacked,
                }],
                order_into_resolution: vec![mid()],
            },
            resolution: RecallTraceResolution {
                outcome: RecallTraceResolutionOutcome::NotDeclared,
                gaps: vec![
                    RecallTraceGap {
                        item: RecallTraceDroppedId {
                            kind: RankedItemKindWire::Memory,
                            id: mid(),
                        },
                        reason: Some(RecallTraceDropReason::Filter),
                    },
                    RecallTraceGap {
                        item: RecallTraceDroppedId {
                            kind: RankedItemKindWire::Memory,
                            id: mid(),
                        },
                        reason: None,
                    },
                ],
            },
            embed: RecallTraceEmbed {
                cue_latency_ms: 0.75,
                query_latency_ms: 0.5,
                query_reused_cue: false,
                query_hedge_fired: false,
                query_hedge_won: false,
                semantic_unavailable: false,
            },
        })),
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    };
    cases.push(resp_case(
        "resp_recall_trace",
        ResponseBody::Recall(recall_trace_resp.clone()),
        &recall_trace_resp,
    ));
    // The traced answer over two spaces, each read beside the access path its
    // plan chose: one probed the space's approximate index and read all it
    // covers, the other scanned exactly until its deadline share ended. The
    // frame reports the larger loss of the two.
    let recall_trace_space_reads = {
        use brain_protocol::ops::memory::{
            RecallDegradedWire, RecallTraceCoverage, RecallTraceReadStrategy, RecallTraceSpaceRead,
            RecallTraceSpaceTip, RecallTraceVectorPath, RecallTraceVectorPlan,
            RecallTraceVectorRegime,
        };
        let mut frame = RecallResponseFrame {
            degraded: Some(RecallDegradedWire::SemanticPartial),
            ..recall_trace_resp.clone()
        };
        frame.trace.as_mut().expect("traced recall").space_reads = vec![
            RecallTraceSpaceRead {
                space: SPACE,
                tip: Some(RecallTraceSpaceTip {
                    frames: 3,
                    rows: 9_000,
                }),
                coverage: RecallTraceCoverage::Covered,
                strategy: RecallTraceReadStrategy::ResidentHnsw,
                frames_opened: None,
                rows_visited: Some(96),
                rows_scored: Some(96),
                rows_dropped_dead: Some(0),
                hits: 12,
                latency_micros: 850,
                planned: Some(RecallTraceVectorPlan {
                    path: RecallTraceVectorPath::Ann,
                    regime: RecallTraceVectorRegime::Deepened,
                    ef: Some(64),
                    rows: Some(9_000),
                    estimate_micros: Some(700),
                    share_micros: Some(2_000),
                    index_wanted: false,
                }),
                disk_ivf: None,
            },
            RecallTraceSpaceRead {
                space: FP,
                tip: Some(RecallTraceSpaceTip {
                    frames: 1,
                    rows: 5_000,
                }),
                coverage: RecallTraceCoverage::Behind,
                strategy: RecallTraceReadStrategy::Rescore,
                frames_opened: Some(1),
                rows_visited: Some(3_100),
                rows_scored: Some(3_096),
                rows_dropped_dead: Some(4),
                hits: 7,
                latency_micros: 2_000,
                planned: Some(RecallTraceVectorPlan {
                    path: RecallTraceVectorPath::ExactBounded,
                    regime: RecallTraceVectorRegime::Unfiltered,
                    ef: None,
                    rows: Some(5_000),
                    estimate_micros: Some(3_300),
                    share_micros: Some(2_000),
                    index_wanted: true,
                }),
                disk_ivf: None,
            },
        ];
        frame
    };
    cases.push(resp_case(
        "resp_recall_trace_space_reads",
        ResponseBody::Recall(recall_trace_space_reads.clone()),
        &recall_trace_space_reads,
    ));
    let forget_resp = ForgetResponse {
        memory_id: mid(),
        was_already_forgotten: false,
        edges_removed: 2,
        restore_until: Some(1_800_000_000_000_000_000),
    };
    cases.push(resp_case(
        "resp_forget",
        ResponseBody::Forget(forget_resp),
        &forget_resp,
    ));

    // ---- Typed-graph responses ----
    let entity_create_resp = EntityCreateResponse { entity_id: EID };
    cases.push(resp_case(
        "resp_entity_create",
        ResponseBody::EntityCreate(entity_create_resp),
        &entity_create_resp,
    ));
    let statement_create_resp = StatementCreateResponse {
        statement_id: RID,
        auto_superseded: [0u8; 16],
        chain_root: RID,
    };
    cases.push(resp_case(
        "resp_statement_create",
        ResponseBody::StatementCreate(statement_create_resp),
        &statement_create_resp,
    ));
    let relation_create_resp = RelationCreateResponse { relation_id: RID };
    cases.push(resp_case(
        "resp_relation_create",
        ResponseBody::RelationCreate(relation_create_resp),
        &relation_create_resp,
    ));
    let schema_upload_resp = SchemaUploadResponse {
        namespace: "org".into(),
        schema_version: 1,
        validation_errors: Vec::new(),
    };
    cases.push(resp_case(
        "resp_schema_upload",
        ResponseBody::SchemaUpload(schema_upload_resp.clone()),
        &schema_upload_resp,
    ));
    let invalid_role = ValidationError {
        code: ValidationErrorCode::InvalidRoleShape,
        message: "predicate calibrated: projection role object must be required".into(),
        source_span: Some(SourceSpan {
            line: 14,
            column: 22,
            length: 6,
        }),
    };
    let schema_upload_invalid_role = SchemaUploadResponse {
        namespace: "observatory".into(),
        schema_version: 0,
        validation_errors: SchemaValidationErrorWire::from_validation_errors([&invalid_role]),
    };
    cases.push(resp_case(
        "resp_schema_upload_invalid_role",
        ResponseBody::SchemaUpload(schema_upload_invalid_role.clone()),
        &schema_upload_invalid_role,
    ));
    let materialize_resp = MaterializeProceduralResponse {
        system_block: "## Behaviors\n- step 1".into(),
        statement_ids: vec![RID],
        total_candidates: 1,
        trimmed_by_budget: false,
    };
    cases.push(resp_case(
        "resp_materialize_procedural",
        ResponseBody::MaterializeProcedural(materialize_resp.clone()),
        &materialize_resp,
    ));

    // ---- Query introspection responses ----
    let query_explain_resp = QueryExplainResponse {
        plan_text: "semantic ∪ graph -> rrf(k=60) -> limit 20".into(),
        estimated_cost_ms: 1.25,
    };
    cases.push(resp_case(
        "resp_query_explain",
        ResponseBody::QueryExplain(query_explain_resp.clone()),
        &query_explain_resp,
    ));
    // `total_latency_ms` is f64 here where most timing fields are f32 — the
    // corpus is the only thing that pins which, since both round-trip fine
    // inside an SDK that picks the wrong one consistently.
    let query_trace_resp = QueryTraceResponse {
        trace_text: "semantic 0.4ms -> graph 1.1ms -> fuse 0.2ms".into(),
        total_latency_ms: 2.5,
    };
    cases.push(resp_case(
        "resp_query_trace",
        ResponseBody::QueryTrace(query_trace_resp.clone()),
        &query_trace_resp,
    ));

    // ---- Read-side typed-graph responses ----
    cases.push(resp_case(
        "resp_entity_get",
        ResponseBody::EntityGet(sample_entity_get()),
        &sample_entity_get(),
    ));
    cases.push(resp_case(
        "resp_entity_list",
        ResponseBody::EntityList(sample_entity_list()),
        &sample_entity_list(),
    ));
    cases.push(resp_case(
        "resp_entity_resolve",
        ResponseBody::EntityResolve(sample_entity_resolve()),
        &sample_entity_resolve(),
    ));
    cases.push(resp_case(
        "resp_statement_get",
        ResponseBody::StatementGet(sample_statement_get()),
        &sample_statement_get(),
    ));
    cases.push(resp_case(
        "resp_statement_list",
        ResponseBody::StatementList(sample_statement_list()),
        &sample_statement_list(),
    ));
    cases.push(resp_case(
        "resp_relation_list",
        ResponseBody::RelationListFrom(sample_relation_list()),
        &sample_relation_list(),
    ));

    cases.push(resp_case(
        "resp_memory_list",
        ResponseBody::MemoryList(sample_memory_list_response()),
        &sample_memory_list_response(),
    ));
    cases.push(resp_case(
        "resp_memory_inspect",
        ResponseBody::MemoryInspect(Box::new(sample_memory_inspect_response())),
        &sample_memory_inspect_response(),
    ));
    // The partial view. `edges` carries the same two edges while
    // `edge_total_count` reports the whole anchored set, so the two disagree
    // and `edges_truncated` is set. A client that treats `edges.len()` as the
    // edge count, or that ignores the flag, is wrong against this vector and
    // right against `resp_memory_inspect`: the pair pins both states of the
    // bool and both the agreeing and disagreeing count. The vector is trimmed
    // to two edges to keep the golden small — it pins the encoding of the
    // truncated shape, not a realistic cut point.
    let mut continued = sample_memory_inspect_response();
    let page = continued.assertion_inspect.as_mut().unwrap();
    page.assertions = InspectPage::new(
        page.assertions().to_vec(),
        2,
        Some(inspect_cursor(InspectCollection::Assertions)),
    )
    .unwrap();
    let ComposeReceiptView::Completed { outcomes, .. } =
        &mut page.receipt.as_mut().unwrap().compose
    else {
        panic!("fixture composition completed");
    };
    *outcomes = InspectPage::new(
        outcomes.rows().to_vec(),
        2,
        Some(inspect_cursor(InspectCollection::ComposeOutcomes)),
    )
    .unwrap();
    cases.push(resp_case(
        "resp_memory_inspect_page",
        ResponseBody::MemoryInspect(Box::new(continued.clone())),
        &continued,
    ));

    let mut memory_inspect_truncated = MemoryInspectResponse {
        assertion_inspect: Some(sample_assertion_inspect(Vec::new())),
        ..sample_memory_inspect_response()
    };
    memory_inspect_truncated.links.total = Some(517);
    memory_inspect_truncated.links.truncated = true;
    cases.push(resp_case(
        "resp_memory_inspect_truncated",
        ResponseBody::MemoryInspect(Box::new(memory_inspect_truncated.clone())),
        &memory_inspect_truncated,
    ));

    cases.push(resp_case(
        "resp_graph_fetch",
        ResponseBody::GraphFetch(sample_graph_fetch_response()),
        &sample_graph_fetch_response(),
    ));

    // ---- Cognitive read-side responses ----
    cases.push(resp_case(
        "resp_plan",
        ResponseBody::Plan(sample_plan()),
        &sample_plan(),
    ));
    cases.push(resp_case(
        "resp_reason",
        ResponseBody::Reason(sample_reason()),
        &sample_reason(),
    ));
    // Final frame of a `trace = true` PLAN/REASON: exercises the opt-in
    // per-stage trace wire path, mirroring `resp_recall_trace`.
    cases.push(resp_case(
        "resp_plan_trace",
        ResponseBody::Plan(sample_plan_trace()),
        &sample_plan_trace(),
    ));
    cases.push(resp_case(
        "resp_reason_trace",
        ResponseBody::Reason(sample_reason_trace()),
        &sample_reason_trace(),
    ));
    cases.push(resp_case(
        "resp_link",
        ResponseBody::Link(sample_link()),
        &sample_link(),
    ));

    // ---- Transaction responses ----
    let txn_begin_resp = TxnBeginResponse {
        txn_id: RID,
        timeout_seconds: 30,
        started_at_unix_nanos: 1_700_000_000_000_000_000,
    };
    cases.push(resp_case(
        "resp_txn_begin",
        ResponseBody::TxnBegin(txn_begin_resp),
        &txn_begin_resp,
    ));
    let txn_commit_resp = TxnCommitResponse {
        txn_id: RID,
        committed_at_unix_nanos: 1_700_000_001_000_000_000,
        operations_applied: 3,
    };
    cases.push(resp_case(
        "resp_txn_commit",
        ResponseBody::TxnCommit(txn_commit_resp),
        &txn_commit_resp,
    ));
    let txn_abort_resp = TxnAbortResponse {
        txn_id: RID,
        operations_discarded: 2,
    };
    cases.push(resp_case(
        "resp_txn_abort",
        ResponseBody::TxnAbort(txn_abort_resp),
        &txn_abort_resp,
    ));

    // ---- Entity type introspection ----
    let entity_type_list_req = EntityTypeListRequest {
        limit: 100,
        cursor: b"Person".to_vec(),
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_type_list",
        RequestBody::EntityTypeList(entity_type_list_req.clone()),
        &entity_type_list_req,
    ));
    cases.push(resp_case(
        "resp_entity_type_list",
        ResponseBody::EntityTypeList(sample_entity_type_list()),
        &sample_entity_type_list(),
    ));

    // ---- Extractor introspection ----
    let extractor_list_req = ExtractorListRequest {
        limit: 100,
        cursor: Vec::new(),
        act_as: None,
    };
    cases.push(req_case(
        "req_extractor_list",
        RequestBody::ExtractorList(extractor_list_req.clone()),
        &extractor_list_req,
    ));
    cases.push(resp_case(
        "resp_extractor_list",
        ResponseBody::ExtractorList(sample_extractor_list()),
        &sample_extractor_list(),
    ));

    // ---- Space & session registry ----
    let space_create_req = SpaceCreateRequest {
        metadata: Some(vec![0x01, 0x02, 0x03]),
        act_as: None,
        extraction: ExtractionMode::Enabled,
    };
    cases.push(req_case(
        "req_space_create",
        RequestBody::SpaceCreate(space_create_req.clone()),
        &space_create_req,
    ));
    let space_create_extraction_disabled_req = SpaceCreateRequest {
        extraction: ExtractionMode::Disabled,
        ..space_create_req
    };
    cases.push(req_case(
        "req_space_create_extraction_disabled",
        RequestBody::SpaceCreate(space_create_extraction_disabled_req.clone()),
        &space_create_extraction_disabled_req,
    ));
    let space_create_resp = SpaceCreateResponse {
        space: SPACE_STR.into(),
        created: true,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        last_active_unix_nanos: 1_700_000_000_000_000_000,
        memory_count: 0,
        session_count: 1,
    };
    cases.push(resp_case(
        "resp_space_create",
        ResponseBody::SpaceCreate(space_create_resp.clone()),
        &space_create_resp,
    ));
    let space_list_req = SpaceListRequest {
        limit: 100,
        cursor: vec![0x11; 16],
        spaces: vec!["support-bot:user123".into(), "support-bot:user456".into()],
        act_as: None,
    };
    cases.push(req_case(
        "req_space_list",
        RequestBody::SpaceList(space_list_req.clone()),
        &space_list_req,
    ));
    let space_list_resp = SpaceListResponse {
        spaces: vec![SpaceView {
            space: SPACE_STR.into(),
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            last_active_unix_nanos: 1_700_000_000_500_000_000,
            memory_count: 42,
            session_count: 3,
        }],
        next_cursor: vec![0x22; 16],
        cross_shard_complete: false,
    };
    cases.push(resp_case(
        "resp_space_list",
        ResponseBody::SpaceList(space_list_resp.clone()),
        &space_list_resp,
    ));
    let space_delete_req = SpaceDeleteRequest { act_as: None };
    cases.push(req_case(
        "req_space_delete",
        RequestBody::SpaceDelete(space_delete_req.clone()),
        &space_delete_req,
    ));
    let space_delete_resp = SpaceDeleteResponse {
        space: SPACE_STR.into(),
        existed: true,
        memories_forgotten: 42,
    };
    cases.push(resp_case(
        "resp_space_delete",
        ResponseBody::SpaceDelete(space_delete_resp.clone()),
        &space_delete_resp,
    ));
    let space_status_req = SpaceStatusRequest { act_as: None };
    cases.push(req_case(
        "req_space_status",
        RequestBody::SpaceStatus(space_status_req.clone()),
        &space_status_req,
    ));
    let space_status_resp = SpaceStatusResponse {
        accepted_write_lsn: 42,
        settled_through_lsn: 40,
        settled: false,
        quiescent: false,
        extraction_pending: 1,
        entity_resolution_pending: 0,
        statement_indexing_pending: 0,
        lexical_publication_pending: 0,
        statement_vectors_queued: 0,
        statement_vectors_in_flight: 1,
        links_pending: 1,
        auto_edges_pending: 0,
        temporal_edges_pending: 0,
        consolidation_pending: 3,
        failed_writes: 2,
        open_references: 5,
        ambiguous_references: 1,
        unkeyed_references: 3,
        refused_facts: 4,
        first_failure: Some(brain_protocol::ops::space_state::SpaceStatusFailure {
            write_lsn: 41,
            member: 0,
            stage: LifecycleStage::Extraction,
            cause: LifecycleFailureCause::RetryExhausted,
            at_unix_nanos: Some(1_766_000_000_000_000_123),
            memory_id: Some(1_u128 << 64),
        }),
        latest_failure: Some(brain_protocol::ops::space_state::SpaceStatusFailure {
            write_lsn: 42,
            member: 1,
            stage: LifecycleStage::TemporalEdges,
            cause: LifecycleFailureCause::PublicationFailed,
            at_unix_nanos: None,
            memory_id: None,
        }),
        schema_rederivation: SchemaRederivationStatus::idle(STORED_SCHEMA_GENERATION),
        embedding_pending: 0,
        processing_lag: 0,
        processing_lag_budget: 0,
    };
    cases.push(resp_case(
        "resp_space_status",
        ResponseBody::SpaceStatus(space_status_resp.clone()),
        &space_status_resp,
    ));
    // SPACE_STATE pins both arms of `Known`: exact counts beside store sizes
    // the engine cannot report while it rebuilds.
    let space_state_req = SpaceStateRequest { act_as: None };
    cases.push(req_case(
        "req_space_state",
        RequestBody::SpaceState(space_state_req.clone()),
        &space_state_req,
    ));
    let count = |value| Count::Exact { value };
    let space_state_resp = SpaceStateResponse {
        counts: Known::Exact {
            value: SpaceCounts {
                memories: count(42),
                entities: count(7),
                relations: count(3),
                sessions: count(2),
                statements: count(5),
                forgotten: Count::Unindexed,
            },
        },
        by_kind: Known::Exact {
            value: MemoryKindCounts {
                episodic: count(35),
                semantic: count(7),
                consolidated: count(0),
            },
        },
        stored_bytes: Known::Exact {
            value: StoreClassBytes {
                records: 4096,
                vectors: 8192,
                lexical: 1024,
                graph: 512,
            },
        },
        stats_epoch: 9,
        extraction: ExtractionMode::Enabled,
    };
    cases.push(resp_case(
        "resp_space_state",
        ResponseBody::SpaceState(space_state_resp.clone()),
        &space_state_resp,
    ));
    let rebuilding = UnknownReason::Rebuilding;
    let space_state_bytes = SpaceStateResponse {
        counts: Known::Unknown { reason: rebuilding },
        by_kind: Known::Unknown { reason: rebuilding },
        stored_bytes: Known::Unknown { reason: rebuilding },
        stats_epoch: 10,
        extraction: ExtractionMode::Disabled,
    };
    cases.push(resp_case(
        "resp_space_state_bytes",
        ResponseBody::SpaceState(space_state_bytes.clone()),
        &space_state_bytes,
    ));
    let examined = (1_u64 << 53) + 5;
    let skipped = 2;
    let space_status = SpaceStatusResponse {
        accepted_write_lsn: 43,
        settled_through_lsn: 43,
        settled: true,
        quiescent: true,
        extraction_pending: 0,
        entity_resolution_pending: 0,
        statement_indexing_pending: 0,
        lexical_publication_pending: 0,
        statement_vectors_queued: 0,
        statement_vectors_in_flight: 0,
        links_pending: 0,
        auto_edges_pending: 0,
        temporal_edges_pending: 0,
        consolidation_pending: 0,
        failed_writes: 0,
        open_references: 0,
        ambiguous_references: 0,
        unkeyed_references: 0,
        refused_facts: 0,
        first_failure: None,
        latest_failure: None,
        schema_rederivation: SchemaRederivationStatus::new(
            STORED_SCHEMA_GENERATION,
            true,
            examined,
            examined - skipped,
            skipped,
            0,
            0,
        )
        .expect("completed schema re-derivation progress"),
        embedding_pending: 0,
        processing_lag: 0,
        processing_lag_budget: 0,
    };
    cases.push(resp_case(
        "resp_space_status_schema_rederivation",
        ResponseBody::SpaceStatus(space_status.clone()),
        &space_status,
    ));
    // RECEIPT_LOOKUP pins both selectors and every answer.
    let receipt_lookup_req = ReceiptLookupRequest {
        by: ReceiptLookupBy::IdempotencyKey([0x33; 16]),
        act_as: None,
    };
    cases.push(req_case(
        "req_receipt_lookup",
        RequestBody::ReceiptLookup(receipt_lookup_req.clone()),
        &receipt_lookup_req,
    ));
    let receipt_lookup_by_id = ReceiptLookupRequest {
        by: ReceiptLookupBy::ServerRequestId(ServerRequestId(u128::from_be_bytes(RID))),
        act_as: None,
    };
    cases.push(req_case(
        "req_receipt_lookup_by_request_id",
        RequestBody::ReceiptLookup(receipt_lookup_by_id.clone()),
        &receipt_lookup_by_id,
    ));
    let receipt_found = ReceiptLookupResponse::Found {
        receipt: Box::new(Receipt::new(
            Opcode::EncodeReq.as_u16(),
            ServerRequestId(u128::from_be_bytes([0x44; 16])),
            ReceiptOutcome::Ok,
        )),
    };
    cases.push(resp_case(
        "resp_receipt_lookup_found",
        ResponseBody::ReceiptLookup(receipt_found.clone()),
        &receipt_found,
    ));
    for (name, answer) in [
        (
            "resp_receipt_lookup_in_flight",
            ReceiptLookupResponse::InFlight,
        ),
        (
            "resp_receipt_lookup_not_found",
            ReceiptLookupResponse::NotFound,
        ),
    ] {
        cases.push(resp_case(
            name,
            ResponseBody::ReceiptLookup(answer.clone()),
            &answer,
        ));
    }
    let session_create_req = SessionCreateRequest {
        session_id: 7,
        title: Some("project alpha".into()),
        act_as: None,
    };
    cases.push(req_case(
        "req_session_create",
        RequestBody::SessionCreate(session_create_req.clone()),
        &session_create_req,
    ));
    let session_create_resp = SessionCreateResponse {
        space_id: SPACE,
        session_id: 7,
        created: true,
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        last_active_unix_nanos: 1_700_000_000_000_000_000,
        memory_count: 0,
    };
    cases.push(resp_case(
        "resp_session_create",
        ResponseBody::SessionCreate(session_create_resp.clone()),
        &session_create_resp,
    ));
    let session_list_req = SessionListRequest {
        limit: 50,
        cursor: Vec::new(),
        act_as: None,
    };
    cases.push(req_case(
        "req_session_list",
        RequestBody::SessionList(session_list_req.clone()),
        &session_list_req,
    ));
    let session_list_resp = SessionListResponse {
        space_id: SPACE,
        sessions: vec![SessionView {
            session_id: 7,
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            last_active_unix_nanos: 1_700_000_000_900_000_000,
            title: Some("project alpha".into()),
            memory_count: 12,
        }],
        next_cursor: [
            1_700_000_000_900_000_000_u64.to_be_bytes(),
            7_u64.to_be_bytes(),
        ]
        .concat(),
    };
    cases.push(resp_case(
        "resp_session_list",
        ResponseBody::SessionList(session_list_resp.clone()),
        &session_list_resp,
    ));
    let session_delete_req = SessionDeleteRequest {
        session_id: 7,
        hard: false,
        act_as: None,
    };
    cases.push(req_case(
        "req_session_delete",
        RequestBody::SessionDelete(session_delete_req.clone()),
        &session_delete_req,
    ));
    let session_delete_resp = SessionDeleteResponse {
        space_id: SPACE,
        session_id: 7,
        existed: true,
        memories_forgotten: 12,
    };
    cases.push(resp_case(
        "resp_session_delete",
        ResponseBody::SessionDelete(session_delete_resp.clone()),
        &session_delete_resp,
    ));

    // ---- Tenant LLM provider credentials (0x0076-0x0079) ----
    //
    // The PUT golden pins a plaintext `api_key` field, because that is the
    // contract: a key crosses the wire exactly once, in this one frame. The
    // value is obviously synthetic, and pinning the field is the point — it
    // is the reason the op refuses a connection whose transport does not
    // protect its contents.
    let llm_credential_put_req = LlmCredentialPutRequest {
        kind: "openai".into(),
        provider: "acme-public".into(),
        base_url: "https://api.openai.com/v1".into(),
        model: "gpt-4.1-mini".into(),
        api_key: Some("sk-test-not-a-real-key".into()),
        act_as: None,
    };
    cases.push(req_case(
        "req_llm_credential_put",
        RequestBody::LlmCredentialPut(llm_credential_put_req.clone()),
        &llm_credential_put_req,
    ));
    let llm_credential_model_req = LlmCredentialPutRequest {
        model: "gpt-updated".into(),
        api_key: None,
        ..llm_credential_put_req
    };
    cases.push(req_case(
        "req_llm_credential_put_model",
        RequestBody::LlmCredentialPut(llm_credential_model_req.clone()),
        &llm_credential_model_req,
    ));
    let llm_credential_put_resp = LlmCredentialPutResponse {
        kind: "openai".into(),
        provider: "acme-public".into(),
        base_url: "https://api.openai.com/v1".into(),
        model: "gpt-4.1-mini".into(),
        fingerprint: "\u{2026}-key".into(),
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        replaced: false,
    };
    cases.push(resp_case(
        "resp_llm_credential_put",
        ResponseBody::LlmCredentialPut(llm_credential_put_resp.clone()),
        &llm_credential_put_resp,
    ));

    let llm_credential_get_req = LlmCredentialGetRequest { act_as: None };
    cases.push(req_case(
        "req_llm_credential_get",
        RequestBody::LlmCredentialGet(llm_credential_get_req.clone()),
        &llm_credential_get_req,
    ));
    // The populated arm: a read answers with provider, model and a display
    // fingerprint, and never with anything a key can be rebuilt from.
    let llm_credential_get_resp = LlmCredentialGetResponse {
        credential: Some(LlmCredentialView {
            kind: "openai".into(),
            provider: "acme-public".into(),
            base_url: "https://api.openai.com/v1".into(),
            model: "gpt-4.1-mini".into(),
            fingerprint: "\u{2026}-key".into(),
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            inherited: false,
        }),
    };
    cases.push(resp_case(
        "resp_llm_credential_get",
        ResponseBody::LlmCredentialGet(llm_credential_get_resp.clone()),
        &llm_credential_get_resp,
    ));
    // The empty arm pinned separately: `None` is the state a namespace sits
    // in before it registers anything, so its encoding is part of the
    // contract rather than an edge case.
    let llm_credential_get_resp_empty = LlmCredentialGetResponse { credential: None };
    cases.push(resp_case(
        "resp_llm_credential_get_absent",
        ResponseBody::LlmCredentialGet(llm_credential_get_resp_empty.clone()),
        &llm_credential_get_resp_empty,
    ));

    let llm_credential_delete_req = LlmCredentialDeleteRequest { act_as: None };
    cases.push(req_case(
        "req_llm_credential_delete",
        RequestBody::LlmCredentialDelete(llm_credential_delete_req.clone()),
        &llm_credential_delete_req,
    ));
    let llm_credential_delete_resp = LlmCredentialDeleteResponse { existed: true };
    cases.push(resp_case(
        "resp_llm_credential_delete",
        ResponseBody::LlmCredentialDelete(llm_credential_delete_resp.clone()),
        &llm_credential_delete_resp,
    ));

    let llm_credential_verify_req = LlmCredentialVerifyRequest { act_as: None };
    cases.push(req_case(
        "req_llm_credential_verify",
        RequestBody::LlmCredentialVerify(llm_credential_verify_req.clone()),
        &llm_credential_verify_req,
    ));
    for (name, outcome, detail) in [
        (
            "resp_llm_credential_verify",
            VerifyOutcome::Unauthorized,
            Some("the provider rejected the registered key"),
        ),
        ("resp_llm_credential_verify_ok", VerifyOutcome::Ok, None),
        (
            "resp_llm_credential_verify_not_found",
            VerifyOutcome::NotFound,
            Some("the provider endpoint or registered model was not found"),
        ),
        (
            "resp_llm_credential_verify_unreachable",
            VerifyOutcome::Unreachable,
            Some("the provider endpoint could not be reached or did not accept the check"),
        ),
        (
            "resp_llm_credential_verify_refused_by_policy",
            VerifyOutcome::RefusedByPolicy,
            Some("the provider destination or redirect was refused by policy"),
        ),
        (
            "resp_llm_credential_verify_tls_error",
            VerifyOutcome::TlsError,
            Some("the provider TLS connection failed"),
        ),
        (
            "resp_llm_credential_verify_timeout",
            VerifyOutcome::Timeout,
            Some("the provider check timed out"),
        ),
        (
            "resp_llm_credential_verify_rate_limited",
            VerifyOutcome::RateLimited,
            Some("the provider rate limited the check"),
        ),
    ] {
        let response = LlmCredentialVerifyResponse {
            outcome,
            provider: "openai".into(),
            model: "gpt-4.1-mini".into(),
            detail: detail.map(String::from),
        };
        cases.push(resp_case(
            name,
            ResponseBody::LlmCredentialVerify(response.clone()),
            &response,
        ));
    }

    // ---- Tenant embedding credentials (0x007A-0x007C) ----
    //
    // Deliberately parallel to the LLM credential vectors above, field for
    // field, so that a diff between the two families shows only what the
    // contract actually differs on: an embedding credential carries no `kind`
    // and no `base_url`, carries no `model` on the way *in*, and answers with
    // a `vector_space` and a registration `probe`.
    //
    // The absent `model` on the request is the safety property. A shard's
    // HNSW holds vectors from one embedding model and hosts many tenants, so
    // a tenant names a provider registry entry and the operator's entry fixes
    // the model, the width and the vector space.
    //
    // Like the LLM PUT, this golden pins a plaintext `api_key`: a key crosses
    // the wire exactly once, in this one frame, which is why the op refuses a
    // connection whose transport does not protect its contents. The value is
    // obviously a fixture, and the response's `fingerprint` is its last four
    // characters — that is the whole of what a read ever gives back.
    let embed_credential_put_req = EmbedCredentialPutRequest {
        provider: "house-openai".into(),
        api_key: "not-a-real-key".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_embed_credential_put",
        RequestBody::EmbedCredentialPut(embed_credential_put_req.clone()),
        &embed_credential_put_req,
    ));
    // `probe` is `Ok` because that is the only outcome a PUT *response* can
    // carry. Registration measures the vector space from the rows the
    // provider returns, so a probe that was refused or that reached nobody
    // never produces a response at all: the first is condemned and the second
    // measured no space. `vector_space` is the recorded `measured:` identity
    // of the shard's index, and acceptance means the tenant's endpoint was
    // measured into that same space.
    let embed_credential_put_resp = EmbedCredentialPutResponse {
        provider: "house-openai".into(),
        model: "text-embedding-3-small".into(),
        vector_space: "measured:00000000000000000000000000000001".into(),
        fingerprint: "\u{2026}-key".into(),
        created_at_unix_nanos: 1_700_000_000_000_000_000,
        replaced: false,
        probe: EmbedCredentialProbeOutcome::Ok,
    };
    cases.push(resp_case(
        "resp_embed_credential_put",
        ResponseBody::EmbedCredentialPut(embed_credential_put_resp.clone()),
        &embed_credential_put_resp,
    ));

    let embed_credential_get_req = EmbedCredentialGetRequest { act_as: None };
    cases.push(req_case(
        "req_embed_credential_get",
        RequestBody::EmbedCredentialGet(embed_credential_get_req.clone()),
        &embed_credential_get_req,
    ));
    // The populated arm. `inherited` is `true` because an embedding
    // credential is only ever written at the namespace base, so a caller
    // reading from a space resolves the namespace's key rather than one of
    // its own — and must know that before revoking it, since the revocation
    // takes the key away from every other space too.
    let embed_credential_get_resp = EmbedCredentialGetResponse {
        credential: Some(EmbedCredentialView {
            provider: "house-openai".into(),
            model: "text-embedding-3-small".into(),
            vector_space: "measured:00000000000000000000000000000001".into(),
            fingerprint: "\u{2026}-key".into(),
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            inherited: true,
        }),
    };
    cases.push(resp_case(
        "resp_embed_credential_get",
        ResponseBody::EmbedCredentialGet(embed_credential_get_resp.clone()),
        &embed_credential_get_resp,
    ));
    // The empty arm pinned separately: a namespace that has registered no
    // embedding key is the state every namespace starts in, and the server's
    // `credential` field is not `skip_serializing_if`, so the key is present
    // and its value is an explicit CBOR null. A client that omits the key
    // instead encodes different bytes.
    let embed_credential_get_resp_empty = EmbedCredentialGetResponse { credential: None };
    cases.push(resp_case(
        "resp_embed_credential_get_absent",
        ResponseBody::EmbedCredentialGet(embed_credential_get_resp_empty.clone()),
        &embed_credential_get_resp_empty,
    ));

    let embed_credential_delete_req = EmbedCredentialDeleteRequest { act_as: None };
    cases.push(req_case(
        "req_embed_credential_delete",
        RequestBody::EmbedCredentialDelete(embed_credential_delete_req.clone()),
        &embed_credential_delete_req,
    ));
    let embed_credential_delete_resp = EmbedCredentialDeleteResponse { existed: true };
    cases.push(resp_case(
        "resp_embed_credential_delete",
        ResponseBody::EmbedCredentialDelete(embed_credential_delete_resp.clone()),
        &embed_credential_delete_resp,
    ));

    // ---- Admin reconciliation requests / responses ----
    // Distinct ids pin every UUID position, especially source vs candidate.
    const PROPOSAL_A: [u8; 16] = [0xa1; 16];
    const PROPOSAL_B: [u8; 16] = [0xa2; 16];
    const MERGE_AUDIT: [u8; 16] = [0xa3; 16];

    let admin_list_merge_proposals_req = AdminListMergeProposalsRequest { limit: 37 };
    cases.push(req_case(
        "req_admin_list_merge_proposals",
        RequestBody::AdminListMergeProposals(admin_list_merge_proposals_req),
        &admin_list_merge_proposals_req,
    ));
    // Synthetic wire values: non-zero status / resolution stamps deliberately
    // exercise every field, although the server's pending-only listing returns
    // zero for those fields. Scores are distinct, exactly representable f32s.
    let admin_list_merge_proposals_resp = AdminListMergeProposalsResponse {
        proposals: vec![
            MergeProposalView {
                proposal_id: PROPOSAL_A,
                source_entity: [0xb1; 16],
                candidate_entity: [0xb2; 16],
                confidence: 0.75,
                tier_that_proposed: 2,
                status: 1,
                proposed_at_unix_nanos: EVENT_AT + 101,
                last_recheck_confidence: 0.875,
                last_recheck_unix_nanos: EVENT_AT + 202,
                resolved_at_unix_nanos: EVENT_AT + 303,
            },
            MergeProposalView {
                proposal_id: PROPOSAL_B,
                source_entity: [0xb3; 16],
                candidate_entity: [0xb4; 16],
                confidence: 0.625,
                tier_that_proposed: 3,
                status: 2,
                proposed_at_unix_nanos: EVENT_AT + 404,
                last_recheck_confidence: 0.5,
                last_recheck_unix_nanos: EVENT_AT + 505,
                resolved_at_unix_nanos: EVENT_AT + 606,
            },
        ],
    };
    cases.push(resp_case(
        "resp_admin_list_merge_proposals",
        ResponseBody::AdminListMergeProposals(admin_list_merge_proposals_resp.clone()),
        &admin_list_merge_proposals_resp,
    ));

    let admin_approve_merge_req = AdminApproveMergeRequest {
        proposal_id: PROPOSAL_A,
    };
    cases.push(req_case(
        "req_admin_approve_merge",
        RequestBody::AdminApproveMerge(admin_approve_merge_req),
        &admin_approve_merge_req,
    ));
    let admin_approve_merge_resp = AdminApproveMergeResponse {
        proposal_id: PROPOSAL_A,
        audit_id: MERGE_AUDIT,
    };
    cases.push(resp_case(
        "resp_admin_approve_merge",
        ResponseBody::AdminApproveMerge(admin_approve_merge_resp),
        &admin_approve_merge_resp,
    ));

    let admin_reject_merge_req = AdminRejectMergeRequest {
        proposal_id: PROPOSAL_B,
    };
    cases.push(req_case(
        "req_admin_reject_merge",
        RequestBody::AdminRejectMerge(admin_reject_merge_req),
        &admin_reject_merge_req,
    ));
    let admin_reject_merge_resp = AdminRejectMergeResponse {
        proposal_id: PROPOSAL_B,
    };
    cases.push(resp_case(
        "resp_admin_reject_merge",
        ResponseBody::AdminRejectMerge(admin_reject_merge_resp),
        &admin_reject_merge_resp,
    ));

    let admin_list_pending_contradictions_req = AdminListPendingContradictionsRequest { limit: 19 };
    cases.push(req_case(
        "req_admin_list_pending_contradictions",
        RequestBody::AdminListPendingContradictions(admin_list_pending_contradictions_req),
        &admin_list_pending_contradictions_req,
    ));
    // As above, non-zero outcomes are synthetic codec coverage; live pending
    // rows have outcome 0. Each nested UUID list also has two distinct entries.
    let admin_list_pending_contradictions_resp = AdminListPendingContradictionsResponse {
        contradictions: vec![
            ContradictionAuditView {
                audit_id: [0xc1; 16],
                subject_id: [0xc2; 16],
                predicate_id: 513,
                contradicting_statement_ids: vec![[0xc3; 16], [0xc4; 16]],
                detected_at_unix_nanos: EVENT_AT + 707,
                outcome: 1,
            },
            ContradictionAuditView {
                audit_id: [0xd1; 16],
                subject_id: [0xd2; 16],
                predicate_id: 1027,
                contradicting_statement_ids: vec![[0xd3; 16], [0xd4; 16]],
                detected_at_unix_nanos: EVENT_AT + 808,
                outcome: 2,
            },
        ],
    };
    cases.push(resp_case(
        "resp_admin_list_pending_contradictions",
        ResponseBody::AdminListPendingContradictions(
            admin_list_pending_contradictions_resp.clone(),
        ),
        &admin_list_pending_contradictions_resp,
    ));

    // ---- Capabilities + subscription event ----
    cases.push(resp_case(
        "resp_get_capabilities",
        ResponseBody::GetCapabilities(sample_get_capabilities()),
        &sample_get_capabilities(),
    ));
    cases.push(resp_case(
        "resp_subscribe_event",
        ResponseBody::SubscribeEvent(sample_subscribe_event()),
        &sample_subscribe_event(),
    ));

    // ---- Keepalive responses ----
    let pong_resp = PongResponse {
        client_timestamp_unix_nanos: 1_700_000_000_000_000_000,
        server_timestamp_unix_nanos: 1_700_000_000_500_000_000,
    };
    cases.push(resp_case(
        "resp_pong",
        ResponseBody::Pong(pong_resp),
        &pong_resp,
    ));
    let server_ping_resp = ServerPingResponse {
        server_timestamp_unix_nanos: 1_700_000_000_000_000_000,
    };
    cases.push(resp_case(
        "resp_server_ping",
        ResponseBody::ServerPing(server_ping_resp),
        &server_ping_resp,
    ));

    // ---- ERROR responses: cover every category ----
    //
    // The case list is walked out of `ErrorCategory` through two exhaustive
    // `match`es rather than written out as an array. `ErrorCategory` is not
    // `#[non_exhaustive]`, so a category added to the enum makes both matches
    // below fail to compile until it is given a successor and a representative
    // code: a missing category is a build error, not a corpus that quietly
    // covers one fewer case than its name claims.
    //
    // What the matches cannot catch: a new variant wired in as an unreachable
    // dead end (its own `return None` arm, with nothing naming it as a
    // successor). The compiler forces the author to name it; it does not force
    // them to put it in the chain.
    fn next_error_category(category: ErrorCategory) -> Option<ErrorCategory> {
        Some(match category {
            ErrorCategory::Protocol => ErrorCategory::Authentication,
            ErrorCategory::Authentication => ErrorCategory::Authorization,
            ErrorCategory::Authorization => ErrorCategory::Validation,
            ErrorCategory::Validation => ErrorCategory::NotFound,
            ErrorCategory::NotFound => ErrorCategory::Conflict,
            ErrorCategory::Conflict => ErrorCategory::ResourceExhausted,
            ErrorCategory::ResourceExhausted => ErrorCategory::Internal,
            ErrorCategory::Internal => ErrorCategory::Unavailable,
            ErrorCategory::Unavailable => ErrorCategory::OperatorIntervention,
            ErrorCategory::OperatorIntervention => return None,
        })
    }

    // Fixture name and the representative code pinned for each category.
    fn error_category_sample(category: ErrorCategory) -> (&'static str, ErrorCode) {
        match category {
            ErrorCategory::Protocol => ("resp_error_protocol", ErrorCode::BadMagic),
            ErrorCategory::Authentication => {
                ("resp_error_authentication", ErrorCode::Unauthenticated)
            }
            ErrorCategory::Authorization => {
                ("resp_error_authorization", ErrorCode::PermissionDenied)
            }
            ErrorCategory::Validation => ("resp_error_validation", ErrorCode::InvalidArgument),
            ErrorCategory::NotFound => ("resp_error_not_found", ErrorCode::MemoryNotFound),
            ErrorCategory::Conflict => ("resp_error_conflict", ErrorCode::IdempotencyConflict),
            ErrorCategory::ResourceExhausted => {
                ("resp_error_resource_exhausted", ErrorCode::OutOfSlots)
            }
            ErrorCategory::Internal => ("resp_error_internal", ErrorCode::Internal),
            ErrorCategory::Unavailable => ("resp_error_unavailable", ErrorCode::ShardUnavailable),
            ErrorCategory::OperatorIntervention => (
                "resp_error_operator_intervention",
                ErrorCode::ShardStorageFaulted,
            ),
        }
    }

    for category in std::iter::successors(Some(ErrorCategory::Protocol), |category| {
        next_error_category(*category)
    }) {
        let (name, code) = error_category_sample(category);
        let err = ErrorResponse {
            code: ErrorCodeWire::from(code),
            category: ErrorCategoryWire::from(category),
            message: "fixed error message".into(),
            details: Some(ErrorDetails {
                field: Some("top_k".into()),
                expected: Some("[1, 1000]".into()),
                actual: Some("5000".into()),
                lifecycle_reason: None,
            }),
            retry_after_ms: None,
        };
        cases.push(resp_case(name, ResponseBody::Error(err.clone()), &err));
    }

    for (name, code, message) in [
        (
            "resp_error_space_required",
            ErrorCode::SpaceRequired,
            "request requires a space",
        ),
        (
            "resp_error_exact_space_unsupported",
            ErrorCode::ExactSpaceUnsupported,
            "command not supported on an exact space",
        ),
        (
            "resp_error_llm_credential_base_url_key_required",
            ErrorCode::LlmCredentialBaseUrlKeyRequired,
            "a new API key is required to register or change the credential provider or Base URL",
        ),
        (
            "resp_error_vector_space_mismatch",
            ErrorCode::VectorSpaceMismatch,
            "the embedding endpoint answers in vector space `measured:0123456789abcdef0123456789abcdef` and this deployment's vectors live in `declared:fedcba9876543210fedcba9876543210`",
        ),
        (
            "resp_error_llm_credential_missing",
            ErrorCode::LlmCredentialMissing,
            "no LLM provider credential for namespace acme: register a chat credential before verifying it",
        ),
    ] {
        let err = ErrorResponse {
            code: ErrorCodeWire::from(code),
            category: ErrorCategoryWire::from(code.category()),
            message: message.into(),
            details: None,
            retry_after_ms: None,
        };
        cases.push(resp_case(name, ResponseBody::Error(err.clone()), &err));
    }

    let missing_subject = ErrorResponse {
        code: ErrorCodeWire::from(ErrorCode::InvalidArgument),
        category: ErrorCategoryWire::from(ErrorCategory::Validation),
        message: "invalid request: delegated ENCODE requires act_as.subject".into(),
        details: Some(ErrorDetails {
            field: Some("act_as.subject".into()),
            expected: Some("non-empty subject".into()),
            actual: None,
            lifecycle_reason: None,
        }),
        retry_after_ms: None,
    };
    cases.push(resp_case(
        "resp_error_encode_missing_subject",
        ResponseBody::Error(missing_subject.clone()),
        &missing_subject,
    ));

    // Dedicated ActAsDenied case: a per-request-identity denial, distinct
    // from the generic PermissionDenied authorization error above.
    let act_as_denied = ErrorResponse {
        code: ErrorCodeWire::from(ErrorCode::ActAsDenied),
        category: ErrorCategoryWire::from(ErrorCategory::Authorization),
        message: "principal not entitled to act_as".into(),
        details: None,
        retry_after_ms: None,
    };
    cases.push(resp_case(
        "resp_error_act_as_denied",
        ResponseBody::Error(act_as_denied.clone()),
        &act_as_denied,
    ));

    // ---- Full frames (header + payload), incl. the vector-trailer case ----
    cases.push(frame_case(
        "frame_hello",
        Opcode::Hello,
        0x00,
        0,
        RequestBody::Hello(sample_hello()).encode(),
    ));
    cases.push(frame_case(
        "frame_welcome",
        Opcode::Welcome,
        0x00,
        0,
        ResponseBody::Welcome(sample_welcome()).encode(),
    ));
    cases.push(frame_case(
        "frame_encode",
        Opcode::EncodeReq,
        0x00,
        2,
        encode_request(
            &RequestBody::Encode(sample_encode()),
            request_envelope(Opcode::EncodeReq).as_ref(),
        ),
    ));
    // ENCODE_VECTOR_DIRECT: the encoded payload is CBOR followed by a raw
    // little-endian f32 trailer (appended by RequestBody::encode). This is
    // the one case where the wire payload is NOT pure CBOR.
    cases.push(frame_case(
        "frame_encode_vector_direct",
        Opcode::EncodeVectorDirectReq,
        0x00,
        3,
        encode_request(
            &RequestBody::EncodeVectorDirect(sample_encode_vector_direct()),
            request_envelope(Opcode::EncodeVectorDirectReq).as_ref(),
        ),
    ));
    // Error frame on a per-op stream.
    let err_frame_body = ResponseBody::Error(ErrorResponse {
        code: ErrorCodeWire::from(ErrorCode::MemoryNotFound),
        category: ErrorCategoryWire::from(ErrorCategory::NotFound),
        message: "fixed error message".into(),
        details: None,
        retry_after_ms: None,
    });
    cases.push(frame_case(
        "frame_error",
        Opcode::Error,
        0x00,
        2,
        encode_response(&err_frame_body, response_envelope(&err_frame_body).as_ref()),
    ));
    // Final streaming RECALL_RESP frame (EOS flag set in the header).
    let recall_eos = ResponseBody::Recall(RecallResponseFrame {
        event_result: None,
        checked_answer: None,
        trace: None,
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
        estimated_remaining: Some(0),
        settled_through_lsn: 0,
        accepted_write_lsn: 0,
        degraded: None,
    });
    cases.push(frame_case(
        "frame_recall_eos",
        Opcode::RecallResp,
        0x80,
        2,
        encode_response(&recall_eos, response_envelope(&recall_eos).as_ref()),
    ));

    const ENT_DUP: [u8; 16] = [0x66; 16];
    const ENT_AUDIT: [u8; 16] = [0x77; 16];
    const ENT_STALE: [u8; 16] = [0x88; 16];

    // ---- Entity requests ----

    // ENTITY_GET (0x0131). Only two fields, and the interesting one is `act_as`:
    // it is `skip_serializing_if = "Option::is_none"`, so this is the sole vector
    // proving the key is spelled `act_as` and carries a two-string map on a
    // *read* op. (The None-is-omitted half of that contract is already pinned by
    // req_entity_create vs req_entity_create_act_as.)
    let entity_get = EntityGetRequest {
        entity_id: EID,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_entity_get",
        RequestBody::EntityGet(entity_get.clone()),
        &entity_get,
    ));

    // ENTITY_UPDATE (0x0132). Full-desired-state write, so every mutable field
    // is populated. Pins two things nothing else does: `aliases` is a 3-element
    // ordered list (a decoder that sorts or dedupes them re-encodes differently),
    // and `attributes_blob` is a bare `Vec<u8>` with NO `serde_bytes` attribute —
    // it must encode as a CBOR *array of integers*, not a byte string. An SDK
    // that maps every blob field to bytes produces different bytes here.
    let entity_update = EntityUpdateRequest {
        entity_id: EID,
        canonical_name: "Ada Lovelace".into(),
        aliases: vec![
            "Ada L.".into(),
            "A. Lovelace".into(),
            "Countess of Lovelace".into(),
        ],
        attributes_blob: b"role=mathematician;team=analytical-engine".to_vec(),
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_update",
        RequestBody::EntityUpdate(entity_update.clone()),
        &entity_update,
    ));

    let entity_rename = EntityRenameRequest {
        entity_id: EID,
        new_canonical_name: "Augusta Ada King".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_rename",
        RequestBody::EntityRename(entity_rename.clone()),
        &entity_rename,
    ));

    // ENTITY_MERGE (0x0134) pins distinct survivor and merged ids.
    // `confidence` is f32: 0.87 is not representable in binary16, so the
    // golden bytes pin a 4-byte CBOR float and an SDK widening to f64 fails.
    let entity_merge = EntityMergeRequest {
        survivor: EID,
        merged: ENT_DUP,
        confidence: 0.87,
        reason: "same github handle and work email domain".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_merge",
        RequestBody::EntityMerge(entity_merge.clone()),
        &entity_merge,
    ));

    // ENTITY_UNMERGE (0x0135). Pins the direction of the operation: the field is
    // `merged_entity` (the absorbed record, ENT_DUP), never the survivor. An SDK
    // that names it after the survivor still round-trips against itself.
    let entity_unmerge = EntityUnmergeRequest {
        merged_entity: ENT_DUP,
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_unmerge",
        RequestBody::EntityUnmerge(entity_unmerge.clone()),
        &entity_unmerge,
    ));

    // ENTITY_RESOLVE (0x0136). Two adjacent free-text fields with clearly
    // different content (a swap is visible), a non-zero `entity_type_hint`
    // (0 means "no hint", so a dropped field would look like the legal
    // cross-type path and silently change server behaviour), `allow_create =
    // true` (non-default — an SDK defaulting it to false turns a create-on-miss
    // into a NotFound), and `act_as` present so tenant-scoped resolution is
    // pinned on the one op where cross-tenant leakage would be worst.
    let entity_resolve = EntityResolveRequest {
        candidate_name: "Ada L.".into(),
        resolution_context: "standup notes: mentioned alongside Charles Babbage".into(),
        entity_type_hint: 7,
        allow_create: true,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_entity_resolve",
        RequestBody::EntityResolve(entity_resolve.clone()),
        &entity_resolve,
    ));

    // ENTITY_LIST (0x0137). The widest entity request: eight fields, three of
    // them numeric and two of them bool.
    //   - entity_type_id / mention_count_min / limit hold 4 / 3 / 250 — three
    //     distinct u32s, so any pairwise transposition changes the bytes.
    //   - include_tombstoned = true, include_merged = false — deliberately
    //     *different* so a swap of the two adjacent bools is visible.
    //   - `cursor` is a non-empty `Vec<u8>` with no `serde_bytes`: like
    //     attributes_blob it must encode as a CBOR array of integers. This is
    //     the only vector in the corpus that pins an opaque continuation token,
    //     and the only one that pins it as an array rather than a byte string.
    //   - `act_as` present: ENTITY_LIST enumerates a whole tenant keyspace.
    let entity_list = EntityListRequest {
        entity_type_id: 4,
        name_prefix: "Ada".into(),
        kind: "person".into(),
        mention_count_min: 3,
        include_tombstoned: true,
        include_merged: false,
        limit: 250,
        cursor: b"page:2:ada-lovelace".to_vec(),
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_entity_list",
        RequestBody::EntityList(entity_list.clone()),
        &entity_list,
    ));

    // ENTITY_TOMBSTONE (0x0138). Uses a *third* entity id (ENT_STALE) so this
    // case cannot be satisfied by a decoder that hard-codes EID, and carries a
    // non-empty `reason` — the reason string is folded into the idempotency
    // request hash on the server, so an SDK that drops it makes two semantically
    // different tombstones collide in the 24h idempotency cache.
    let entity_tombstone = EntityTombstoneRequest {
        entity_id: ENT_STALE,
        reason: "bad extraction: matched a product name, not a person".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_entity_tombstone",
        RequestBody::EntityTombstone(entity_tombstone.clone()),
        &entity_tombstone,
    ));

    // ---- Entity responses ----

    // ENTITY_UPDATE reply (0x01B2). Carries the post-update EntityView. This is
    // a *second, fully distinct* EntityView in the corpus: resp_entity_get's
    // sample uses a single alias, mention_count 3, entity_type_id 1 and
    // embedding_version 1, so a decoder that mixed up any two of the four u32s
    // (entity_type_id / mention_count / embedding_version / flags) would still
    // match it. Here they are 4 / 17 / 5 / 0 — all distinct — and the two
    // timestamps are far apart rather than one second apart, so a
    // created/updated swap is obvious in the bytes.
    let entity_after_update = EntityView {
        entity_id: EID,
        entity_type_id: 4,
        kind: None,
        canonical_name: Some("Ada Lovelace".into()),
        normalized_name: Some("ada lovelace".into()),
        aliases: vec![
            "Ada L.".into(),
            "A. Lovelace".into(),
            "Countess of Lovelace".into(),
        ],
        attributes_blob: b"role=mathematician;team=analytical-engine".to_vec(),
        mention_count: 17,
        created_at_unix_nanos: Some(1_759_000_000_000_000_000),
        updated_at_unix_nanos: Some(EVENT_AT),
        merged_into: [0u8; 16],
        embedding_version: 5,
        flags: 0,
    };
    let entity_update_resp = EntityUpdateResponse {
        entity: entity_after_update,
    };
    cases.push(resp_case(
        "resp_entity_update",
        ResponseBody::EntityUpdate(entity_update_resp.clone()),
        &entity_update_resp,
    ));

    // ENTITY_RENAME returns the canonical spelling, alias trail, and embedding revision.
    let entity_after_rename = EntityView {
        entity_id: EID,
        entity_type_id: 4,
        kind: None,
        canonical_name: Some("Augusta Ada King".into()),
        normalized_name: Some("augusta ada king".into()),
        aliases: vec![
            "Ada L.".into(),
            "A. Lovelace".into(),
            "Countess of Lovelace".into(),
            // Old canonical name, moved into aliases by the rename.
            "Ada Lovelace".into(),
        ],
        attributes_blob: b"role=mathematician;team=analytical-engine".to_vec(),
        mention_count: 17,
        created_at_unix_nanos: Some(1_759_000_000_000_000_000),
        updated_at_unix_nanos: Some(1_767_312_000_000_000_000),
        merged_into: [0u8; 16],
        embedding_version: 6,
        flags: 0,
    };
    let entity_rename_resp = EntityRenameResponse {
        entity: entity_after_rename,
    };
    cases.push(resp_case(
        "resp_entity_rename",
        ResponseBody::EntityRename(entity_rename_resp.clone()),
        &entity_rename_resp,
    ));

    // ENTITY_MERGE reply (0x01B4). `audit_id` is a MergeId, not an EntityId —
    // ENT_AUDIT is distinct from both merge participants so an SDK echoing back
    // the survivor or the merged id instead of the audit row fails here.
    // `grace_period_seconds` carries the server's real default (7 days) rather
    // than 0, so a dropped field is not indistinguishable from "no grace".
    let entity_merge_resp = EntityMergeResponse {
        audit_id: ENT_AUDIT,
        grace_period_seconds: 604_800,
    };
    cases.push(resp_case(
        "resp_entity_merge",
        ResponseBody::EntityMerge(entity_merge_resp),
        &entity_merge_resp,
    ));

    // ENTITY_UNMERGE reply (0x01B5). Single field, and the pin is which id it
    // is: the handler returns the *restored* (formerly merged-away) entity,
    // ENT_DUP — not the survivor. Pairs with req_entity_unmerge so the two
    // halves of the round trip name the same id.
    let entity_unmerge_resp = EntityUnmergeResponse {
        restored_entity_id: ENT_DUP,
    };
    cases.push(resp_case(
        "resp_entity_unmerge",
        ResponseBody::EntityUnmerge(entity_unmerge_resp),
        &entity_unmerge_resp,
    ));

    // ENTITY_TOMBSTONE reply (0x01B8). Single u64 nanosecond timestamp. The
    // value is large enough (2026-01-02) that it needs a full 8-byte CBOR
    // integer, so an SDK truncating to u32 / i32 or emitting unix *seconds* or
    // *millis* cannot match. Distinct from EVENT_AT for the same reason.
    let entity_tombstone_resp = EntityTombstoneResponse {
        tombstoned_at_unix_nanos: 1_767_312_000_000_000_000,
    };
    cases.push(resp_case(
        "resp_entity_tombstone",
        ResponseBody::EntityTombstone(entity_tombstone_resp),
        &entity_tombstone_resp,
    ));

    // ============================================================================
    // OPTIONAL — drop this block if you want to stay strictly on the 13 opcodes.
    //
    // Gap found while drafting: across the ENTIRE corpus, `EntityView.merged_into`
    // is always [0; 16] and `EntityView.flags` is always 0. Nothing pins the
    // merged-entity read shape, and `flags` is exactly the "silently defaults to
    // the same bytes" case the corpus exists to catch (bit 0 = TOMBSTONED,
    // bit 1 = MERGED, per brain_metadata::tables::entity::flags).
    //
    // None of my 13 opcodes can carry that coherently — ENTITY_UPDATE /
    // ENTITY_RENAME both return an active entity, and merge / unmerge / tombstone
    // return no view at all. This is a second ENTITY_GET_RESP case (a distinct
    // case name, not a replacement for resp_entity_get) that fills the hole:
    // reading a record that has been merged into EID and tombstoned as part of
    // the cleanup, so both flag bits and merged_into are non-zero.
    // ============================================================================
    let entity_merged_away = EntityView {
        entity_id: ENT_DUP,
        entity_type_id: 4,
        kind: None,
        canonical_name: Some("A. Lovelace".into()),
        normalized_name: Some("a. lovelace".into()),
        aliases: vec!["Lovelace, A.".into()],
        attributes_blob: b"role=mathematician".to_vec(),
        mention_count: 2,
        created_at_unix_nanos: Some(1_759_500_000_000_000_000),
        updated_at_unix_nanos: Some(1_767_312_000_000_000_000),
        // Non-zero: this record redirects to EID.
        merged_into: EID,
        embedding_version: 3,
        // TOMBSTONED | MERGED — the only non-zero `flags` in the corpus.
        flags: 3,
    };
    let entity_get_merged_resp = EntityGetResponse {
        entity: entity_merged_away,
        // The returned view is the merged-away record itself (entity_id ==
        // the requested id, still carrying merged_into), so no redirect hop
        // was walked to reach it — the chain is empty.
        resolved_from: Vec::new(),
        duplicate_candidates: Vec::new(),
    };
    cases.push(resp_case(
        "resp_entity_get_merged",
        ResponseBody::EntityGet(entity_get_merged_resp.clone()),
        &entity_get_merged_resp,
    ));

    const REL_ID: [u8; 16] = [
        0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e,
        0x6f,
    ];
    const REL_OLD_ID: [u8; 16] = [0x71; 16];
    const REL_NEW_ID: [u8; 16] = [0x72; 16];
    const REL_TO_EID: [u8; 16] = [0x73; 16];
    const STMT_ID: [u8; 16] = [
        0x80, 0x81, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8c, 0x8d, 0x8e,
        0x8f,
    ];
    const STMT_OLD_ID: [u8; 16] = [0x91; 16];
    const STMT_NEW_ID: [u8; 16] = [0x92; 16];
    const STMT_AUDIT_ID: [u8; 16] = [0x93; 16];
    // Shared `act_as` for the relation/statement ops that route it.
    let graph_act_as = ActAs {
        namespace: "tenant-acme".into(),
        space: SPACE_STR.into(),
        subject: String::new(),
        grant: 0,
    };

    // =====================================================================
    // Relation requests
    // =====================================================================

    // RELATION_GET (0x0151). Pins the two-field read request plus `act_as`
    // on a *read* op — `follow_supersession` is `true` (the non-default
    // value), so an SDK that hardcodes or drops the flag produces different
    // bytes instead of an accidentally-matching `false`.
    let relation_get = RelationGetRequest {
        relation_id: REL_ID,
        follow_supersession: true,
        act_as: Some(graph_act_as.clone()),
    };
    cases.push(req_case(
        "req_relation_get",
        RequestBody::RelationGet(relation_get.clone()),
        &relation_get,
    ));

    // RELATION_SUPERSEDE (0x0152). The only case that pins a *nested*
    // `RelationCreateRequest` inside another request map. This is the only
    // relation case with a non-empty `properties_blob`, a
    // non-zero `extractor_id`, and a non-zero `valid_to_unix_nanos` (the
    // existing `req_relation_create` leaves all three at their sentinels).
    // NOTE: `properties_blob` is a plain `Vec<u8>` with no `serde_bytes`
    // attribute, so it encodes as a CBOR *array of ints*, not a byte string.
    let relation_supersede = RelationSupersedeRequest {
        old_relation_id: REL_OLD_ID,
        new_relation: RelationCreateRequest {
            relation_type: "org:managed_by".into(),
            definition: None,
            from_entity: EID,
            to_entity: REL_TO_EID,
            properties_blob: b"since=2024-03-01;weight=0.80".to_vec(),
            evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes(), REL_ID]),
            extractor_id: 3,
            confidence: 0.72,
            valid_from_unix_nanos: EVENT_AT,
            valid_to_unix_nanos: EVENT_AT + 86_400_000_000_000,
            session_id: 11,
            act_as: Some(graph_act_as.clone()),
        },
        act_as: None,
    };
    cases.push(req_case(
        "req_relation_supersede",
        RequestBody::RelationSupersede(relation_supersede.clone()),
        &relation_supersede,
    ));

    // RELATION_TOMBSTONE (0x0153). Pins that a retired relation is classified
    // the same way a retired statement is: a `reason: u8` from the closed
    // audit set plus a free-text `reason_message`. Letting the two families
    // disagree — a bare `String` reason on one side — is a shape an SDK gets
    // wrong in whichever direction it guesses.
    let relation_tombstone = RelationTombstoneRequest {
        relation_id: REL_ID,
        reason: 2,
        reason_message: "superseded by a corrected extraction run".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_relation_tombstone",
        RequestBody::RelationTombstone(relation_tombstone.clone()),
        &relation_tombstone,
    ));

    // RELATION_LIST_FROM (0x0154). Pins the eight-field filter map with every
    // filter engaged: both time bounds non-zero and unequal, the two adjacent
    // bools holding *different* values (so a transposition is visible), a
    // non-default `limit`, and a non-empty opaque `cursor`.
    let relation_list_from = RelationListFromRequest {
        from_entity: EID,
        relation_type_filter: "org:mentors".into(),
        label_filter: "mentor".into(),
        validity: brain_protocol::ValidityFilterWire::AsOf {
            at_unix_nanos: EVENT_AT,
        },
        include_superseded: true,
        include_tombstoned: false,
        limit: 250,
        cursor: vec![0x01, 0x9a, 0x2f, 0x00],
        act_as: Some(graph_act_as.clone()),
    };
    cases.push(req_case(
        "req_relation_list_from",
        RequestBody::RelationListFrom(relation_list_from.clone()),
        &relation_list_from,
    ));

    // RELATION_LIST_TO (0x0155). Structurally identical to LIST_FROM except
    // the anchor field is named `to_entity`. Every scalar here is deliberately
    // *different* from the LIST_FROM case (swapped bools, different filter
    // string / limit / cursor / time window), so an SDK that encodes one type
    // with the other's field name — or reuses one request builder for both —
    // produces different bytes rather than a coincidental match.
    let relation_list_to = RelationListToRequest {
        to_entity: REL_TO_EID,
        relation_type_filter: "org:managed_by".into(),
        label_filter: String::new(),
        validity: brain_protocol::ValidityFilterWire::Window {
            from_unix_nanos: Some(EVENT_AT - 7_200_000_000_000),
            to_unix_nanos: Some(EVENT_AT + 1_800_000_000_000),
        },
        include_superseded: false,
        include_tombstoned: true,
        limit: 64,
        cursor: vec![0x02, 0x7f, 0x11],
        act_as: Some(graph_act_as.clone()),
    };
    cases.push(req_case(
        "req_relation_list_to",
        RequestBody::RelationListTo(relation_list_to.clone()),
        &relation_list_to,
    ));

    // RELATION_TRAVERSE (0x0156). The only relation request carrying a
    // `Vec<String>`; it is non-empty and multi-element so element ordering is
    // pinned. `direction` is `2` (= Both), not the `0` (= Outgoing) default —
    // a decoder that silently defaults the direction byte is caught. `max_depth`
    // and `max_nodes` are distinct non-default values (4 / 500) so a
    // transposition of the two adjacent u32s is visible.
    let relation_traverse = RelationTraverseRequest {
        start_entity: EID,
        relation_types: vec!["org:mentors".into(), "org:managed_by".into()],
        direction: 2,
        max_depth: 4,
        max_nodes: 500,
        labels: vec!["mentor".into(), "manage".into()],
        validity: brain_protocol::ValidityFilterWire::AsOf {
            at_unix_nanos: EVENT_AT,
        },
        include_superseded: true,
        include_qualified: true,
        act_as: Some(graph_act_as.clone()),
    };
    cases.push(req_case(
        "req_relation_traverse",
        RequestBody::RelationTraverse(relation_traverse.clone()),
        &relation_traverse,
    ));

    // =====================================================================
    // Relation responses
    // =====================================================================

    // Two contrasting `RelationView`s. The existing `sample_relation_view()`
    // leaves `properties_blob`, `extractor_id`, `valid_to`, `superseded_by`,
    // `supersedes`, `tombstoned*` and `symmetric` all at their sentinels.
    // Between these two every one of them carries a non-sentinel value in at
    // least one view, and the two views disagree on `tombstoned` / `symmetric`
    // / `evidence` so the fields are proven to be per-item rather than
    // frame-level.
    //
    // `rel_view_tip` is a chain tip that was later tombstoned by a FORGET
    // cascade; `rel_view_prior` is the superseded predecessor.
    let rel_view_tip = RelationView {
        // Only place in the corpus that pins an EMPTY evidence list on a
        // relation view: a client that treats the list as non-optional, or
        // that elides an empty array, round-trips every populated case fine
        // and fails here. It is also the one symmetric relation.
        identity: RelationIdentity {
            symmetric: true,
            evidence: RelationEvidence {
                assertion_times: Vec::new(),
                count: 0,
                sources: Vec::new(),
            },
            ..sample_typed_relation_identity(
                REL_NEW_ID,
                "org:managed_by",
                Some(sample_relation_origin()),
            )
        },
        chain_root: REL_ID,
        polarity: AssertionPolarity::Positive,
        modality: AssertionModality::Actual,
        recurrence: Recurrence::Single,
        from_entity: EID,
        to_entity: REL_TO_EID,
        from_caption: Default::default(),
        to_caption: Default::default(),
        properties_blob: b"since=2024-03-01;weight=0.80".to_vec(),
        extractor_id: 3,
        extracted_at_unix_nanos: EVENT_AT,
        confidence: 0.72,
        valid_from_unix_nanos: EVENT_AT,
        valid_to_unix_nanos: EVENT_AT + 86_400_000_000_000,
        version: 3,
        superseded_by: [0u8; 16],
        supersedes: REL_OLD_ID,
        tombstoned: true,
        tombstoned_at_unix_nanos: EVENT_AT + 172_800_000_000_000,
    };
    let rel_view_prior = RelationView {
        identity: sample_typed_relation_identity(REL_OLD_ID, "org:mentors", None),
        chain_root: REL_ID,
        polarity: AssertionPolarity::Positive,
        modality: AssertionModality::Actual,
        recurrence: Recurrence::Single,
        // Reversed endpoints relative to `rel_view_tip`: this is the LIST_TO
        // direction, and swapping `from_entity` / `to_entity` must change bytes.
        from_entity: REL_TO_EID,
        to_entity: EID,
        from_caption: Default::default(),
        to_caption: Default::default(),
        properties_blob: b"since=2023-11-14".to_vec(),
        extractor_id: 7,
        extracted_at_unix_nanos: EVENT_AT - 3_600_000_000_000,
        confidence: 0.55,
        valid_from_unix_nanos: EVENT_AT - 7_200_000_000_000,
        valid_to_unix_nanos: EVENT_AT,
        version: 2,
        superseded_by: REL_NEW_ID,
        supersedes: REL_ID,
        tombstoned: false,
        tombstoned_at_unix_nanos: 0,
    };

    // RELATION_GET reply (0x01D1). Pins the `{relation, returned_via_supersession}`
    // wrapper — an SDK that returns the bare `RelationView` for GET (easy to do,
    // since LIST_FROM/LIST_TO nest views in `items`) fails here.
    // `returned_via_supersession` is `true`, the non-default value.
    let relation_get_resp = RelationGetResponse {
        relation: rel_view_tip.clone(),
        returned_via_supersession: true,
    };
    cases.push(resp_case(
        "resp_relation_get",
        ResponseBody::RelationGet(relation_get_resp.clone()),
        &relation_get_resp,
    ));

    let mut open_relation = rel_view_prior.clone();
    open_relation.identity.relation_type = "brain:related_to".into();
    open_relation.identity.open_label = Some(Box::new(
        OpenRelationLabel::projected(
            "makes room for".into(),
            "reserves space for another person".into(),
            RelationRole::new(GenericRelationSlot::Recipient, None).unwrap(),
            brain_core::PredicateId::from(23),
        )
        .unwrap(),
    ));
    open_relation.properties_blob.clear();
    let open_relation_get = RelationGetResponse {
        relation: open_relation,
        returned_via_supersession: false,
    };
    cases.push(resp_case(
        "resp_relation_get_open",
        ResponseBody::RelationGet(open_relation_get.clone()),
        &open_relation_get,
    ));

    // RELATION_SUPERSEDE reply (0x01D2). Two fields of different types; the
    // `version` is 3 rather than 0/1 so a decoder that defaults it is caught.
    let relation_supersede_resp = RelationSupersedeResponse {
        new_relation_id: REL_NEW_ID,
        version: 3,
    };
    cases.push(resp_case(
        "resp_relation_supersede",
        ResponseBody::RelationSupersede(relation_supersede_resp),
        &relation_supersede_resp,
    ));

    // RELATION_TOMBSTONE reply (0x01D3). Single-field map — pins that the
    // response is a one-key CBOR map, not a bare integer.
    let relation_tombstone_resp = RelationTombstoneResponse {
        tombstoned_at_unix_nanos: EVENT_AT + 172_800_000_000_000,
    };
    cases.push(resp_case(
        "resp_relation_tombstone",
        ResponseBody::RelationTombstone(relation_tombstone_resp),
        &relation_tombstone_resp,
    ));

    // RELATION_LIST_TO reply (0x01D5). The only relation frame in the corpus
    // with more than one item, so per-item ordering is pinned, and the only one
    // with `is_final: false` + a non-empty `next_cursor` — i.e. a genuine
    // mid-stream frame. The existing `resp_relation_list` (LIST_FROM) is a
    // single-item terminal frame with an empty cursor, so a client that assumes
    // "one frame, always final" only breaks here.
    let relation_list_to_resp = RelationListToResponseFrame {
        items: vec![rel_view_tip.clone(), rel_view_prior.clone()],
        next_cursor: vec![0x03, 0xa1, 0x5c, 0x08],
        cumulative_count: 2,
        is_final: false,
    };
    cases.push(resp_case(
        "resp_relation_list_to",
        ResponseBody::RelationListTo(relation_list_to_resp.clone()),
        &relation_list_to_resp,
    ));

    // RELATION_TRAVERSE reply (0x01D6). The only case pinning the doubly-nested
    // `Vec<TraversalPathWire>` → `Vec<TraversalStepWire>` shape (paths, then
    // steps within a path). Two paths of unequal length prove the outer/inner
    // nesting is not flattened; `depth` is 1,2 within the first path so the
    // per-step counter can't be a constant. `truncated: true` is the
    // non-default value.
    let relation_traverse_resp = RelationTraverseResponseFrame {
        paths: vec![
            TraversalPathWire {
                steps: vec![
                    TraversalStepWire {
                        identity: sample_typed_relation_identity(REL_ID, "org:mentors", None),
                        from: EID,
                        to: REL_TO_EID,
                        direction: brain_protocol::StepDirectionWire::Forward,
                        polarity: AssertionPolarity::Positive,
                        modality: AssertionModality::Actual,
                        recurrence: Recurrence::Single,
                        depth: 1,
                    },
                    TraversalStepWire {
                        identity: sample_typed_relation_identity(
                            REL_NEW_ID,
                            "org:managed_by",
                            Some(sample_relation_origin()),
                        ),
                        from: REL_TO_EID,
                        to: SID,
                        direction: brain_protocol::StepDirectionWire::Reverse,
                        polarity: AssertionPolarity::Positive,
                        modality: AssertionModality::Actual,
                        recurrence: Recurrence::Single,
                        depth: 2,
                    },
                ],
            },
            TraversalPathWire {
                steps: vec![TraversalStepWire {
                    identity: sample_projected_relation_identity(),
                    from: EID,
                    to: SID,
                    direction: brain_protocol::StepDirectionWire::Forward,
                    polarity: AssertionPolarity::Positive,
                    modality: AssertionModality::Actual,
                    recurrence: Recurrence::Recurring,
                    depth: 1,
                }],
            },
        ],
        nodes: vec![
            brain_protocol::TraversalNodeWire {
                entity_id: EID,
                name: Some("Sarah Chen".into()),
                kind: Some("person".into()),
            },
            brain_protocol::TraversalNodeWire {
                entity_id: REL_TO_EID,
                name: None,
                kind: None,
            },
        ],
        total_paths: 2,
        truncated: true,
        is_final: true,
    };
    cases.push(resp_case(
        "resp_relation_traverse",
        ResponseBody::RelationTraverse(relation_traverse_resp.clone()),
        &relation_traverse_resp,
    ));

    // =====================================================================
    // Statement requests
    // =====================================================================

    // STATEMENT_GET (0x0141). Same three-field shape as RELATION_GET but keyed
    // on `statement_id`; `follow_supersession` is `true` so the flag is pinned
    // at its non-default value.
    let statement_get_req = StatementGetRequest {
        statement_id: STMT_ID,
        follow_supersession: true,
        act_as: Some(graph_act_as.clone()),
    };
    cases.push(req_case(
        "req_statement_get",
        RequestBody::StatementGet(statement_get_req.clone()),
        &statement_get_req,
    ));

    // STATEMENT_SUPERSEDE (0x0142). Nests a full `StatementCreateRequest`, and
    // is the case that pins the awkward parts of that struct which
    // `req_statement_create` leaves at defaults:
    //
    //   * `kind: Event` with a matching non-zero `event_at_unix_nanos` — the
    //     protocol invariant is "event_at non-zero iff kind == Event", and the
    //     existing create case is a `Fact` with `event_at == 0`, so this is the
    //     only place the coupling is pinned.
    //   * `object: Value(Blob(..))` — `StatementValueWire::Blob` holds a plain
    //     `Vec<u8>` with NO `serde_bytes` attribute, so it encodes as a CBOR
    //     ARRAY OF INTS, not a byte string. Every SDK will be tempted to emit a
    //     bstr here. This is the single most valuable byte in the block.
    //   * the doubly-nested tagged enum `StatementObjectWire::Value` →
    //     `StatementValueWire::Blob`, i.e. externally-tagged inside
    //     externally-tagged: `{"Value": {"Blob": [202,254,208,13]}}`.
    //   * non-zero `extractor_id`, non-zero `valid_to`, `schema_version` 4.
    let statement_supersede = StatementSupersedeRequest {
        old_statement_id: STMT_OLD_ID,
        new_statement: StatementCreateRequest {
            kind: StatementKindWire::Event,
            subject: EID,
            predicate: "org:shipped_release".into(),
            object: StatementObjectWire::Value(StatementValueWire::Blob(vec![
                0xCA, 0xFE, 0xD0, 0x0D,
            ])),
            confidence: 0.83,
            evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes(), STMT_OLD_ID]),
            extractor_id: 5,
            valid_from_unix_nanos: EVENT_AT,
            valid_to_unix_nanos: EVENT_AT + 604_800_000_000_000,
            event_at_unix_nanos: EVENT_AT + 1_800_000_000_000,
            schema_version: 4,
            session_id: 11,
            act_as: Some(graph_act_as.clone()),
        },
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_supersede",
        RequestBody::StatementSupersede(statement_supersede.clone()),
        &statement_supersede,
    ));

    // STATEMENT_TOMBSTONE (0x0143). Pins the split reason encoding: a `u8`
    // code plus a separate free-text `reason_message`. `reason = 3`
    // (SchemaInvalidation) is deliberately not `1`/`2`, so an SDK that
    // hardcodes or drops the code byte is caught.
    let statement_tombstone = StatementTombstoneRequest {
        statement_id: STMT_ID,
        reason: 3,
        reason_message: "predicate org:works_on removed in schema v4".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_tombstone",
        RequestBody::StatementTombstone(statement_tombstone.clone()),
        &statement_tombstone,
    ));

    // STATEMENT_RETRACT (0x0144). Field-for-field identical in shape to
    // STATEMENT_TOMBSTONE, which is exactly the hazard: an SDK can route one
    // opcode's payload through the other's encoder and never notice. Every
    // value here differs from the tombstone case (different statement id,
    // `reason = 2` (UserRequest) not 3, different message), so a crossed wire
    // changes the bytes.
    let statement_retract = StatementRetractRequest {
        statement_id: STMT_OLD_ID,
        reason: 2,
        reason_message: "user asked to delete the dietary-preference statement".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_retract",
        RequestBody::StatementRetract(statement_retract.clone()),
        &statement_retract,
    ));

    // The three currency-moving requests (0x0147-0x0149). All three carry a
    // statement id plus an audit message, so the hazard is the same as the
    // retract/tombstone pair: an SDK can route one opcode's payload through
    // another's encoder. Every value differs between them, and RETIER's
    // `new_tier` is the only field in the corpus that pins a `TrustTier`
    // discriminant on the wire.
    let statement_resolve_conflict = StatementResolveConflictRequest {
        survivor_statement_id: STMT_NEW_ID,
        reason_message: "the curated claim stands; the extraction was wrong".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_resolve_conflict",
        RequestBody::StatementResolveConflict(statement_resolve_conflict.clone()),
        &statement_resolve_conflict,
    ));

    let statement_void = StatementVoidRequest {
        statement_id: STMT_OLD_ID,
        reason_message: "the interval was never valid: the import double-counted".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_void",
        RequestBody::StatementVoid(statement_void.clone()),
        &statement_void,
    ));

    let statement_retier = StatementRetierRequest {
        // `3` is `TrustTier::Curated` — the discriminant, not a bitmask.
        new_tier: 3,
        statement_id: STMT_NEW_ID,
        reason_message: "a curator vouched for it after review".into(),
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_retier",
        RequestBody::StatementRetier(statement_retier.clone()),
        &statement_retier,
    ));

    // STATEMENT_HISTORY (0x0145) has two fields.
    // `include_tombstoned` is `true`, the non-default.
    let statement_history_req = StatementHistoryRequest {
        anchor_id: STMT_OLD_ID,
        include_tombstoned: true,
        limit: 100,
        cursor: Vec::new(),
        act_as: None,
    };
    cases.push(req_case(
        "req_statement_history",
        RequestBody::StatementHistory(statement_history_req.clone()),
        &statement_history_req,
    ));

    // STATEMENT_LIST (0x0146). Ten-field filter map with every filter engaged.
    // `kind = 2` pins the offset-by-one raw filter byte (`0` = no filter,
    // non-zero = `core_byte + 1`, so `2` selects Preference) — an SDK that
    // passes the enum's 0-based storage byte straight through sends `1` and is
    // caught. The two adjacent bools hold different values, both time bounds
    // are non-zero and unequal, and `cursor` is non-empty.
    let statement_list_req = StatementListRequest {
        subject: EID,
        predicate: "org:works_on".into(),
        kind: 2,
        min_confidence: 0.35,
        time_range_start_unix_nanos: EVENT_AT,
        time_range_end_unix_nanos: EVENT_AT + 2_592_000_000_000_000,
        only_current: false,
        include_tombstoned: true,
        limit: 250,
        cursor: vec![0x04, 0xbe, 0x21, 0x09],
        act_as: Some(graph_act_as.clone()),
    };
    cases.push(req_case(
        "req_statement_list",
        RequestBody::StatementList(statement_list_req.clone()),
        &statement_list_req,
    ));

    // =====================================================================
    // Statement responses
    // =====================================================================

    // STATEMENT_SUPERSEDE reply (0x01C2). Three fields where the two ids are
    // distinct and `version` is 4 — the statement supersede reply carries a
    // `chain_root` that the relation one does not, so an SDK sharing a decoder
    // between the two families is caught.
    let statement_supersede_resp = StatementSupersedeResponse {
        new_statement_id: STMT_NEW_ID,
        chain_root: STMT_OLD_ID,
        version: 4,
    };
    cases.push(resp_case(
        "resp_statement_supersede",
        ResponseBody::StatementSupersede(statement_supersede_resp),
        &statement_supersede_resp,
    ));

    // STATEMENT_TOMBSTONE reply (0x01C3). Single-field map. Its timestamp is
    // deliberately different from the relation tombstone reply's so the two
    // one-key maps are not byte-identical.
    let statement_tombstone_resp = StatementTombstoneResponse {
        tombstoned_at_unix_nanos: EVENT_AT + 3_600_000_000_000,
    };
    cases.push(resp_case(
        "resp_statement_tombstone",
        ResponseBody::StatementTombstone(statement_tombstone_resp),
        &statement_tombstone_resp,
    ));

    // STATEMENT_RETRACT reply (0x01C4). Two adjacent u64 nanos fields; the
    // second is the first + 30 days, so they are distinct and a transposition
    // is visible. Nothing else in the corpus pins `will_zero_at_unix_nanos`.
    let statement_retract_resp = StatementRetractResponse {
        retracted_at_unix_nanos: EVENT_AT + 7_200_000_000_000,
        will_zero_at_unix_nanos: EVENT_AT + 7_200_000_000_000 + 2_592_000_000_000_000,
    };
    cases.push(resp_case(
        "resp_statement_retract",
        ResponseBody::StatementRetract(statement_retract_resp),
        &statement_retract_resp,
    ));

    // The three currency-moving replies (0x01C7-0x01C9). Each pairs a u64
    // nanos stamp with one count or tier byte, so a transposition of the two
    // is visible in the bytes. `reverted_valid_to_count` is non-zero on
    // purpose: the void's revert of the `valid_to` it caused is the half of
    // the operation most likely to be dropped, and a corpus of zero would not
    // notice.
    let statement_resolve_conflict_resp = StatementResolveConflictResponse {
        resolved_at_unix_nanos: EVENT_AT + 7_200_000_000_000,
        superseded_count: 2,
    };
    cases.push(resp_case(
        "resp_statement_resolve_conflict",
        ResponseBody::StatementResolveConflict(statement_resolve_conflict_resp),
        &statement_resolve_conflict_resp,
    ));

    let statement_void_resp = StatementVoidResponse {
        voided_at_unix_nanos: EVENT_AT + 10_800_000_000_000,
        reverted_valid_to_count: 1,
    };
    cases.push(resp_case(
        "resp_statement_void",
        ResponseBody::StatementVoid(statement_void_resp),
        &statement_void_resp,
    ));

    let statement_retier_resp = StatementRetierResponse {
        retiered_at_unix_nanos: EVENT_AT + 14_400_000_000_000,
        previous_tier: 1,
    };
    cases.push(resp_case(
        "resp_statement_retier",
        ResponseBody::StatementRetier(statement_retier_resp),
        &statement_retier_resp,
    ));

    // Three `StatementView`s forming one supersession chain, used by the
    // STATEMENT_HISTORY frame below. The existing `sample_statement_view()`
    // pins only the "resolved entity subject / Fact / Value(Text) / not
    // superseded / not tombstoned" shape. These three cover everything it
    // misses, and they disagree with each other on every enum-valued field so
    // nothing can be frame-level or hardcoded:
    //
    //   subject shape:  Pending (flags=1)  |  Memory (flags=2)  |  Entity (flags=0)
    //   kind:           Preference         |  Event             |  Custom(9)
    //   object:         Value(UnixNanos)   |  StatementRef      |  MemoryRef
    //   evidence:       Overflow           |  Inline(2)         |  Inline(1)
    //   is_stateful:    true               |  false             |  true
    //   state:          Superseded         |  Contested         |  Current
    //
    // Chain root. Pending subject: `subject` is the `[0;16]` sentinel and
    // the audit id lives in `subject_pending_audit_id`, with `flags & 1` set.
    // This tri-state (`flags` bit 0 = pending, bit 1 = memory subject, neither
    // = entity) is pinned nowhere else in the corpus. Also the only view with a
    // non-zero `tombstone_reason`.
    let root_view = StatementView {
        statement_id: STMT_OLD_ID,
        kind: StatementKindWire::Preference,
        subject: [0u8; 16],
        subject_pending_audit_id: STMT_AUDIT_ID,
        predicate: "org:preferred_editor".into(),
        // `UnixNanos` and `Integer` are both bare CBOR ints on the wire —
        // only the variant-name key distinguishes them. An SDK that collapses
        // the two numeric variants is caught here and nowhere else.
        object: StatementObjectWire::Value(StatementValueWire::UnixNanos(EVENT_AT)),
        subject_caption: Default::default(),
        object_caption: Default::default(),
        polarity: brain_core::nodes::Polarity::Positive,
        confidence: 0.55,
        // Only place in the corpus that pins an EMPTY evidence list on a
        // statement view — what a claim cites when its evidence could not be
        // resolved, which the read path reports as a degraded row rather than
        // as a failure. `Inline` is the only variant (**I1**).
        evidence: EvidenceRefWire::Inline(Vec::new()),
        extractor_id: 5,
        extracted_at_unix_nanos: EVENT_AT - 86_400_000_000_000,
        schema_version: 3,
        valid_from_unix_nanos: Some(EVENT_AT - 86_400_000_000_000),
        valid_to_unix_nanos: Some(EVENT_AT),
        event_at_unix_nanos: None,
        assertion_times: Vec::new(),
        event_time: None,
        version: 1,
        superseded_by: STMT_NEW_ID,
        supersedes: [0u8; 16],
        chain_root: STMT_OLD_ID,
        tombstoned: true,
        tombstoned_at_unix_nanos: EVENT_AT + 3_600_000_000_000,
        // 3 = SchemaInvalidation.
        tombstone_reason: 3,
        // bit 0 = pending subject.
        flags: 1,
        is_stateful: true,
        state: ClaimStateWire::Superseded,
    };
    // Middle of the chain. Memory subject (`flags & 2`), so the 16 bytes
    // in `subject` are a packed `MemoryId`, not an `EntityId`. Kind is `Event`
    // with the matching non-zero `event_at_unix_nanos` — the read-side half of
    // the invariant pinned by `req_statement_supersede`. Object is
    // `StatementRef`, the last (index 3) `StatementObjectWire` variant.
    let intermediate_view = StatementView {
        statement_id: STMT_NEW_ID,
        kind: StatementKindWire::Event,
        subject: mid().to_be_bytes(),
        subject_pending_audit_id: [0u8; 16],
        predicate: "org:shipped_release".into(),
        object: StatementObjectWire::StatementRef(STMT_OLD_ID),
        subject_caption: Default::default(),
        object_caption: Default::default(),
        polarity: brain_core::nodes::Polarity::Positive,
        confidence: 0.83,
        evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes(), STMT_OLD_ID]),
        extractor_id: 7,
        extracted_at_unix_nanos: EVENT_AT,
        schema_version: 4,
        valid_from_unix_nanos: Some(EVENT_AT),
        valid_to_unix_nanos: Some(EVENT_AT + 604_800_000_000_000),
        event_at_unix_nanos: Some(EVENT_AT + 1_800_000_000_000),
        assertion_times: Vec::new(),
        event_time: None,
        version: 2,
        superseded_by: STMT_ID,
        supersedes: STMT_OLD_ID,
        chain_root: STMT_OLD_ID,
        tombstoned: false,
        tombstoned_at_unix_nanos: 0,
        tombstone_reason: 0,
        // bit 1 = memory subject.
        flags: 2,
        is_stateful: false,
        // Contested alongside `flags: 2`: the subject discriminator and the
        // claim's currency are different columns, and a reader that treats
        // `flags` as a currency bitfield reports this memory subject as a
        // contested claim.
        state: ClaimStateWire::Contested,
    };
    // Current tip. Resolved entity subject (`flags == 0`). Kind is
    // `Custom(9)`: the only NEWTYPE variant of `StatementKindWire`, which
    // serde emits as the map `{"Custom": 9}` while the six built-ins are bare
    // strings. Every SDK hand-models this enum, and one that encodes the kind
    // as an integer discriminant round-trips the built-ins fine and fails only
    // here. Object is `MemoryRef` (variant 2, a raw packed `MemoryId`).
    let tip_view = StatementView {
        statement_id: STMT_ID,
        kind: StatementKindWire::Custom(9),
        subject: EID,
        subject_pending_audit_id: [0u8; 16],
        predicate: "org:custom_signal".into(),
        object: StatementObjectWire::MemoryRef(mid().to_be_bytes()),
        subject_caption: Default::default(),
        object_caption: Default::default(),
        polarity: brain_core::nodes::Polarity::Positive,
        confidence: 0.99,
        evidence: EvidenceRefWire::Inline(vec![mid().to_be_bytes()]),
        extractor_id: 11,
        extracted_at_unix_nanos: EVENT_AT + 3_600_000_000_000,
        schema_version: 5,
        valid_from_unix_nanos: Some(EVENT_AT + 3_600_000_000_000),
        valid_to_unix_nanos: Some(EVENT_AT + 1_209_600_000_000_000),
        event_at_unix_nanos: None,
        assertion_times: Vec::new(),
        event_time: None,
        version: 3,
        superseded_by: [0u8; 16],
        supersedes: STMT_NEW_ID,
        chain_root: STMT_OLD_ID,
        tombstoned: false,
        tombstoned_at_unix_nanos: 0,
        tombstone_reason: 0,
        flags: 0,
        is_stateful: true,
        state: ClaimStateWire::Current,
    };

    // STATEMENT_HISTORY reply (0x01C5). Pins the one response frame that
    // carries `chain_root` + `total_versions` alongside `items` (LIST carries
    // `next_cursor` + `cumulative_count` instead — the two frames are easy to
    // conflate). Three items in ascending `version` order pin the ordering
    // contract, and carry the enum/subject/object coverage described above.
    let statement_history_resp = StatementHistoryResponseFrame {
        items: vec![
            root_view.clone(),
            intermediate_view.clone(),
            tip_view.clone(),
        ],
        chain_root: STMT_OLD_ID,
        total_versions: 3,
        next_cursor: Vec::new(),
        is_final: true,
    };
    cases.push(resp_case(
        "resp_statement_history",
        ResponseBody::StatementHistory(statement_history_resp.clone()),
        &statement_history_resp,
    ));

    // ---- Fixed ids for the schema / txn / subscription / connection cases ----
    //
    // Distinct from RID / SPACE / EID / SID so a fixture that echoes the
    // wrong id field fails loudly rather than matching by coincidence.
    /// Transaction handle.
    const TXN_ID: [u8; 16] = [0x88; 16];
    /// Second space id — pins the *list* shape of `SubscriptionFilter::spaces`
    /// (a one-element list and a scalar are easy to conflate).
    const SPACE_ALT: [u8; 16] = [0x99; 16];
    /// Two distinct packed memory ids for the LINK / UNLINK triple, so a
    /// source/target transposition is visible on the wire. (`sample_link()`
    /// uses `mid()` for both endpoints and therefore cannot catch it.)
    const LINK_SRC: u128 = (5u128 << 72) | (13u128 << 56) | 0x0A_BCDE_u128;
    const LINK_DST: u128 = (9u128 << 72) | (31u128 << 56) | 0x0F_EDCB_u128;

    // ---- Schema requests ----
    //
    // `SCHEMA_UPLOAD` already has a fixture; these four pin the remaining
    // schema verbs. `version` is 3 rather than 0 so the "specific version"
    // path is pinned — `0` means "active version" and an SDK that drops the
    // field entirely would still decode as the default.
    let schema_get_req = SchemaGetRequest {
        namespace: "org".into(),
        version: 3,
        act_as: None,
    };
    cases.push(req_case(
        "req_schema_get",
        RequestBody::SchemaGet(schema_get_req.clone()),
        &schema_get_req,
    ));
    // The only fixture carrying a non-empty *request* cursor: `cursor` is a
    // `Vec<u8>` and `limit == 0` means unlimited, so a paginating client that
    // drops either field silently changes the query rather than erroring.
    let schema_list_req = SchemaListRequest {
        namespace: "org".into(),
        limit: 25,
        cursor: vec![0x9a, 0x02, 0x00, 0x00, 0x03],
        act_as: None,
    };
    cases.push(req_case(
        "req_schema_list",
        RequestBody::SchemaList(schema_list_req.clone()),
        &schema_list_req,
    ));
    // The document text differs from `req_schema_upload`'s so a fixture that
    // cross-wires the two schema-document verbs is visible.
    let schema_validate_req = SchemaValidateRequest {
        schema_document: "namespace org\ndefine relation_type mentors { from Person to Person }\n"
            .into(),
        act_as: None,
        scope: Some(SchemaScope::Namespace),
    };
    cases.push(req_case(
        "req_schema_validate",
        RequestBody::SchemaValidate(schema_validate_req.clone()),
        &schema_validate_req,
    ));
    // Destructive counterpart to SCHEMA_UPLOAD. `force_drop_existing` MUST be
    // `true` (the handler rejects `false`), so this is the one fixture that
    // pins the confirmation flag in its only legal state — an SDK that omits
    // it would have the server read `false` and reject the call at runtime.
    let schema_replace_req = SchemaReplaceRequest {
        schema_document:
            "namespace org\ndefine entity_type Person { attributes { joined_at: timestamp } }\n"
                .into(),
        force_drop_existing: true,
        act_as: None,
        scope: SchemaScope::Namespace,
    };
    cases.push(req_case(
        "req_schema_replace",
        RequestBody::SchemaReplace(schema_replace_req.clone()),
        &schema_replace_req,
    ));
    // Surgical single-declaration narrow. `target_kind` is 1
    // (relation_type) — deliberately not the 0 (predicate) default — so a
    // fixture that hard-codes the discriminant is visible, and `force` is
    // `true` to pin the confirmation flag in a non-default state.
    let schema_drop_req = SchemaDropRequest {
        namespace: "org".into(),
        target_kind: 1,
        target_name: "mentors".into(),
        force: true,
        act_as: None,
        scope: SchemaScope::Namespace,
    };
    cases.push(req_case(
        "req_schema_drop",
        RequestBody::SchemaDrop(schema_drop_req.clone()),
        &schema_drop_req,
    ));

    // ---- Delegated schema requests (`act_as` + `grant`) ----
    //
    // A shared-pool gateway runs schema ops as the tenant. `act_as` is the
    // last key of each map and is omitted when `None`, so the non-delegated
    // fixtures above are byte-identical to their pre-`act_as` form. `grant`
    // is the third, optional key of the `act_as` map (omitted when 0): the
    // read-shaped verbs pin its absence, the mutating verbs pin explicit
    // bitfields: SCHEMA_UPLOAD (16) for UPLOAD, ADMIN (32) for REPLACE / DROP.
    // Wire encoding accepts these bitfields; authorization rejects the
    // non-delegable ADMIN grants. Authorized REPLACE / DROP need SCHEMA_ADMIN.
    let tenant = |grant: u32| {
        Some(ActAs {
            namespace: "org".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant,
        })
    };
    let schema_get_act_as = SchemaGetRequest {
        act_as: tenant(0),
        ..schema_get_req.clone()
    };
    cases.push(req_case(
        "req_schema_get_act_as",
        RequestBody::SchemaGet(schema_get_act_as.clone()),
        &schema_get_act_as,
    ));
    let schema_list_act_as = SchemaListRequest {
        act_as: tenant(0),
        ..schema_list_req.clone()
    };
    cases.push(req_case(
        "req_schema_list_act_as",
        RequestBody::SchemaList(schema_list_act_as.clone()),
        &schema_list_act_as,
    ));
    let schema_validate_act_as = SchemaValidateRequest {
        act_as: tenant(0),
        scope: Some(SchemaScope::Space),
        ..schema_validate_req.clone()
    };
    cases.push(req_case(
        "req_schema_validate_act_as",
        RequestBody::SchemaValidate(schema_validate_act_as.clone()),
        &schema_validate_act_as,
    ));
    let schema_upload_act_as = SchemaUploadRequest {
        schema_document: "namespace org\ndefine entity_type Person\n".into(),
        dry_run: false,
        act_as: tenant(1 << 4),
        scope: SchemaScope::Namespace,
    };
    cases.push(req_case(
        "req_schema_upload_act_as_grant",
        RequestBody::SchemaUpload(schema_upload_act_as.clone()),
        &schema_upload_act_as,
    ));
    // The space-overlay scope, pinned on its own. `act_as` names a space on
    // this fixture AND on `req_schema_upload_act_as_grant` above, but only
    // this one declares at that space — the two differ by the `scope` key
    // alone, which is the contract: a client that reads the scope off
    // `act_as` instead of sending it would encode these two identically and
    // silently make every namespace upload an overlay.
    let schema_upload_space_scope = SchemaUploadRequest {
        scope: SchemaScope::Space,
        ..schema_upload_act_as.clone()
    };
    cases.push(req_case(
        "req_schema_upload_space_scope",
        RequestBody::SchemaUpload(schema_upload_space_scope.clone()),
        &schema_upload_space_scope,
    ));
    let schema_replace_act_as = SchemaReplaceRequest {
        act_as: tenant(1 << 5),
        scope: SchemaScope::Space,
        ..schema_replace_req.clone()
    };
    cases.push(req_case(
        "req_schema_replace_act_as_grant",
        RequestBody::SchemaReplace(schema_replace_act_as.clone()),
        &schema_replace_act_as,
    ));
    let schema_drop_act_as = SchemaDropRequest {
        act_as: tenant(1 << 5),
        scope: SchemaScope::Space,
        ..schema_drop_req.clone()
    };
    cases.push(req_case(
        "req_schema_drop_act_as_grant",
        RequestBody::SchemaDrop(schema_drop_act_as.clone()),
        &schema_drop_act_as,
    ));

    // ---- Schema responses ----

    let schema_get_resp = SchemaGetResponse {
        namespace: "org".into(),
        schema_version: 3,
        schema_document: "namespace org\ndefine entity_type Person { attributes {} }\n".into(),
        uploaded_at_unix_nanos: EVENT_AT,
    };
    cases.push(resp_case(
        "resp_schema_get",
        ResponseBody::SchemaGet(schema_get_resp.clone()),
        &schema_get_resp,
    ));
    // Two items with *different* `has_source_text` pin the bool in both
    // states, and `total` (3) deliberately exceeds `items.len()` (2) with
    // `is_final == false` + a non-empty `next_cursor`, so the mid-stream
    // pagination shape is pinned rather than the terminal single-page one
    // every other list fixture uses.
    let schema_list_resp = SchemaListResponseFrame {
        namespace: "org".into(),
        items: vec![
            SchemaListItemWire {
                schema_version: 3,
                uploaded_at_unix_nanos: EVENT_AT,
                has_source_text: true,
            },
            SchemaListItemWire {
                schema_version: 2,
                uploaded_at_unix_nanos: EVENT_AT - 86_400_000_000_000,
                has_source_text: false,
            },
        ],
        total: 3,
        next_cursor: vec![0x9a, 0x02, 0x00, 0x00, 0x02],
        is_final: false,
    };
    cases.push(resp_case(
        "resp_schema_list",
        ResponseBody::SchemaList(schema_list_resp.clone()),
        &schema_list_resp,
    ));
    // Validation issue coordinates carry distinct line, column and length values.
    let schema_validate_resp = SchemaValidateResponse {
        namespace: "org".into(),
        would_be_version: 0,
        validation_errors: vec![SchemaValidationErrorWire {
            code: "UnknownAttributeType".into(),
            message: "unknown attribute type 'timestampz' on Person.joined_at".into(),
            line: 4,
            column: 17,
            length: 11,
            severity: 2,
        }],
    };
    cases.push(resp_case(
        "resp_schema_validate",
        ResponseBody::SchemaValidate(schema_validate_resp.clone()),
        &schema_validate_resp,
    ));
    // `dropped_count` is the field unique to REPLACE — the count of
    // schema-declared rows removed before the new document landed. 17 is
    // deliberately unlike the version numbers around it.
    let schema_replace_resp = SchemaReplaceResponse {
        namespace: "org".into(),
        schema_version: 4,
        dropped_count: 17,
        validation_errors: Vec::new(),
    };
    cases.push(resp_case(
        "resp_schema_replace",
        ResponseBody::SchemaReplace(schema_replace_resp.clone()),
        &schema_replace_resp,
    ));
    // `dropped` (true) and `live_rows` (5, non-zero) are the fields unique
    // to DROP — a force-drop that left five rows orphaned. `target_kind`
    // (1) / `target_name` echo the request; `schema_version` (4) is the
    // new active version after the narrow.
    let schema_drop_resp = SchemaDropResponse {
        namespace: "org".into(),
        schema_version: 4,
        target_kind: 1,
        target_name: "mentors".into(),
        dropped: true,
        live_rows: 5,
        validation_errors: Vec::new(),
    };
    cases.push(resp_case(
        "resp_schema_drop",
        ResponseBody::SchemaDrop(schema_drop_resp.clone()),
        &schema_drop_resp,
    ));

    // ---- Transaction requests ----
    //
    // The three `*_RESP` bodies already have fixtures; these pin the
    // client→server side. `timeout_seconds` is 45 (not the 30 the response
    // fixture carries) and `txn_id` is TXN_ID (not RID), so a fixture that
    // copies the response's values instead of encoding the request's differs.
    let txn_begin_req = TxnBeginRequest {
        txn_id: TXN_ID,
        timeout_seconds: 45,
        act_as: None,
    };
    cases.push(req_case(
        "req_txn_begin",
        RequestBody::TxnBegin(txn_begin_req.clone()),
        &txn_begin_req,
    ));
    // Without a selector, COMMIT and ABORT have identical bodies. The opcode is the
    // whole discriminator. Both fixtures exist precisely so an SDK that routes
    // one to the other's opcode is caught by the manifest, not by the bytes.
    let txn_commit_req = || TxnCommitRequest {
        txn_id: TXN_ID,
        act_as: None,
    };
    cases.push(req_case(
        "req_txn_commit",
        RequestBody::TxnCommit(txn_commit_req()),
        &txn_commit_req(),
    ));
    let txn_abort_req = || TxnAbortRequest {
        txn_id: TXN_ID,
        act_as: None,
    };
    cases.push(req_case(
        "req_txn_abort",
        RequestBody::TxnAbort(txn_abort_req()),
        &txn_abort_req(),
    ));

    // ---- Subscription ----
    //
    // `SubscriptionFilter` has five independent optional fields and every one
    // is `Some` here. That is the point: a `None` optional is omitted from the
    // CBOR map entirely, so an SDK that drops the field and an SDK that sends
    // `None` are byte-identical — only a populated filter distinguishes them.
    //
    // Specifics: `kinds` uses Semantic/Consolidated (not Episodic = 0, the
    // default a silently-defaulting decoder would produce); `spaces` goes
    // through the bespoke `opt_vec_byte_array16` codec and carries two entries
    // so the list framing is pinned; `similar_to` is the only nested struct in
    // the filter and carries a non-round threshold.
    let subscribe_req = SubscribeRequest {
        filter: SubscriptionFilter {
            session_filter: Some(vec![7, 9]),
            kinds: Some(vec![MemoryKindWire::Semantic, MemoryKindWire::Consolidated]),
            similar_to: Some(SimilarityFilter {
                reference_memory_id: mid(),
                threshold: 0.72,
            }),
            spaces: Some(vec![SPACE, SPACE_ALT]),
            memory_ids: Some(vec![LINK_SRC, LINK_DST]),
        },
        include_history: true,
        from_cursor: Some(brain_protocol::SubscriptionCursor {
            generation: [1; 16],
            position: 4_096,
        }),
        max_inflight: 64,
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_subscribe",
        RequestBody::Subscribe(subscribe_req.clone()),
        &subscribe_req,
    ));
    // Stream id 11 (not 0/1) — a stream-control op whose only field is the
    // *target* stream, which is distinct from the frame header's own stream id.
    let unsubscribe_req = UnsubscribeRequest {
        target_stream_id: 11,
    };
    cases.push(req_case(
        "req_unsubscribe",
        RequestBody::Unsubscribe(unsubscribe_req),
        &unsubscribe_req,
    ));
    // The final cursor is the resume point a client feeds back into SUBSCRIBE.
    let unsubscribe_resp = UnsubscribeResponse {
        target_stream_id: 11,
        final_cursor: Some(brain_protocol::SubscriptionCursor {
            generation: [1; 16],
            position: 4_211,
        }),
    };
    cases.push(resp_case(
        "resp_unsubscribe",
        ResponseBody::Unsubscribe(unsubscribe_resp),
        &unsubscribe_resp,
    ));

    // ---- Keepalive / connection-control requests ----
    //
    // PING carries one client clock reading; the matching PONG_RESP fixture
    // carries two. A distinct sub-second value keeps the two files from
    // sharing bytes.
    let ping_req = PingRequest {
        client_timestamp_unix_nanos: 1_700_000_000_250_000_000,
    };
    cases.push(req_case("req_ping", RequestBody::Ping(ping_req), &ping_req));
    // CLIENT_PONG lists `server_timestamp` FIRST and `client_timestamp`
    // second — the reverse of `PongResponse`. The two values are distinct so
    // an SDK that copies the PONG field order encodes visibly wrong bytes.
    let client_pong_req = ClientPongRequest {
        server_timestamp_unix_nanos: 1_700_000_000_000_000_000,
        client_timestamp_unix_nanos: 1_700_000_000_750_000_000,
    };
    cases.push(req_case(
        "req_client_pong",
        RequestBody::ClientPong(client_pong_req),
        &client_pong_req,
    ));
    // BYE's `reason` is `Option<String>` with no skip attribute, so `None`
    // still occupies a map slot. `Some` is used anyway: it pins the string
    // arm, which is the one a decoder can get wrong.
    let bye_req = ByeRequest {
        reason: Some("client shutting down: rolling deploy".into()),
    };
    cases.push(req_case(
        "req_bye",
        RequestBody::Bye(bye_req.clone()),
        &bye_req,
    ));
    // `reason` is a tagged enum whose payload-bearing variant is the form an
    // SDK is most likely to encode as a bare string (like the unit variants).
    // This is the only fixture pinning `CancellationReason::Other(_)`.
    let cancel_stream_req = CancelStreamRequest {
        target_stream_id: 13,
        reason: CancellationReason::Other("client budget exhausted".into()),
    };
    cases.push(req_case(
        "req_cancel_stream",
        RequestBody::CancelStream(cancel_stream_req.clone()),
        &cancel_stream_req,
    ));
    // Structurally empty request — the payload is an empty CBOR map, NOT a
    // zero-length body or a CBOR null. That distinction is exactly what an
    // SDK gets wrong when it "optimizes away" a fieldless request.
    let get_capabilities_req = GetCapabilitiesRequest { act_as: None };
    cases.push(req_case(
        "req_get_capabilities",
        RequestBody::GetCapabilities(get_capabilities_req.clone()),
        &get_capabilities_req,
    ));
    // Delegated capabilities: the request map carries one optional key.
    // `grant` is 0 and therefore omitted — the nested `act_as`
    // map is the same two-key shape every other op carries.
    let get_capabilities_act_as = GetCapabilitiesRequest {
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_get_capabilities_act_as",
        RequestBody::GetCapabilities(get_capabilities_act_as.clone()),
        &get_capabilities_act_as,
    ));

    // ---- LINK / UNLINK requests ----
    //
    // `Contradicts` is the one edge kind whose weight range is [-1, 1]; the
    // negative weight pins the signed f32 path that every other weight field
    // in the corpus (all non-negative) leaves untested. A present `txn_id`
    // exercises the optional UUID codec.
    let link_req = LinkRequest {
        source: LINK_SRC,
        target: LINK_DST,
        kind: EdgeKindWire::Contradicts,
        weight: -0.75,
        txn_id: Some(TXN_ID),
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_link",
        RequestBody::Link(link_req.clone()),
        &link_req,
    ));
    // UNLINK is LINK minus `weight`. `PartOf` (= 7) is the highest edge-kind
    // discriminant, so a decoder that truncates or mis-maps the repr(u8) enum
    // is caught here rather than at the low end.
    let unlink_req = UnlinkRequest {
        source: LINK_SRC,
        target: LINK_DST,
        kind: EdgeKindWire::PartOf,
        txn_id: Some(TXN_ID),
        act_as: Some(ActAs {
            namespace: "tenant-acme".into(),
            space: SPACE_STR.into(),
            subject: String::new(),
            grant: 0,
        }),
    };
    cases.push(req_case(
        "req_unlink",
        RequestBody::Unlink(unlink_req.clone()),
        &unlink_req,
    ));

    // ---- LINK / UNLINK + stream-control responses ----
    //
    // Counterpart to `resp_link`, but for the idempotent removal verb:
    // `removed` distinguishes "edge existed and was deleted" from
    // "no-op". Endpoints match `req_unlink` so a client can diff the pair.
    let unlink_resp = UnlinkResponse {
        source: LINK_SRC,
        target: LINK_DST,
        kind: EdgeKindWire::PartOf,
        removed: true,
    };
    cases.push(resp_case(
        "resp_unlink",
        ResponseBody::Unlink(unlink_resp),
        &unlink_resp,
    ));
    // ENCODE_VECTOR_DIRECT_RESP reuses the `EncodeResponse` *shape* under a
    // separate opcode (0x00AA). Every value differs from `resp_encode`'s —
    // notably `was_deduplicated: true` and a two-entry `pending_stages` —
    // so a client that routes 0x00AA to the 0x00A2 decoder (or vice versa)
    // cannot pass both fixtures with one hard-coded payload. Unlike the
    // *request*, this body is plain CBOR with no trailing f32 section.
    let encode_vector_direct_resp = EncodeResponse {
        memory_id: LINK_DST,
        was_deduplicated: true,
        salience: 0.82,
        auto_edges_added: 3,
        lsn: 4_711,
        space_id: SPACE,
        session_id: 9,
        kind: MemoryKindWire::Semantic,
        ingested_at: INGESTED_AT + 77_000_000,
        edges_out_count: 5,
        embedding_model_fp: FP,
        pending_stages: vec![StageKind::Extractor, StageKind::AutoEdge],
        has_active_schema: true,
        trace: None,
        processing_lag: 0,
    };
    cases.push(resp_case(
        "resp_encode_vector_direct",
        ResponseBody::EncodeVectorDirect(encode_vector_direct_resp.clone()),
        &encode_vector_direct_resp,
    ));
    // Server ack for `req_cancel_stream` — same `target_stream_id` (13) so the
    // request/ack pair reads as one exchange, plus the server clock reading
    // that is the ack's only other field.
    let cancel_stream_ack = CancelStreamAck {
        target_stream_id: 13,
        cancelled_at_unix_nanos: 1_700_000_000_125_000_000,
    };
    cases.push(resp_case(
        "resp_cancel_stream_ack",
        ResponseBody::CancelStreamAck(cancel_stream_ack),
        &cancel_stream_ack,
    ));

    cases.extend(single_read_cases());
    cases.extend(memory_lifecycle_cases());
    cases.extend(memory_lifecycle_error_cases().map(|(case, _)| case));
    cases
}

// ---------------------------------------------------------------------------
// Coverage drift guard
// ---------------------------------------------------------------------------

/// Opcode families and the representative member exercised by the corpus.
///
/// Brain's wire surface has many opcodes; the corpus pins one representative
/// per family plus every error category and the vector-trailer special case.
/// New opcode FAMILIES MUST be added here and given a case above. Individual
/// opcodes within an already-covered family are checked structurally by the
/// in-crate `RequestBody` / `ResponseBody` round-trip unit tests.
fn required_families() -> Vec<(&'static str, Opcode)> {
    vec![
        ("handshake.hello", Opcode::Hello),
        ("handshake.welcome", Opcode::Welcome),
        ("handshake.auth", Opcode::Auth),
        ("handshake.auth_ok", Opcode::AuthOk),
        ("memory.encode", Opcode::EncodeReq),
        ("memory.encode_resp", Opcode::EncodeResp),
        ("memory.encode_vector_direct", Opcode::EncodeVectorDirectReq),
        ("memory.recall", Opcode::RecallReq),
        ("memory.recall_resp", Opcode::RecallResp),
        ("memory.forget", Opcode::ForgetReq),
        ("memory.forget_resp", Opcode::ForgetResp),
        ("memory.get", Opcode::MemoryGetReq),
        ("memory.get_resp", Opcode::MemoryGetResp),
        ("session.get", Opcode::SessionGetReq),
        ("session.get_resp", Opcode::SessionGetResp),
        ("memory.similar", Opcode::MemorySimilarReq),
        ("memory.similar_resp", Opcode::MemorySimilarResp),
        ("memory.speakers", Opcode::MemorySpeakersReq),
        ("memory.speakers_resp", Opcode::MemorySpeakersResp),
        ("memory.list", Opcode::MemoryListReq),
        ("memory.list_resp", Opcode::MemoryListResp),
        ("memory.history", Opcode::MemoryHistoryReq),
        ("memory.history_resp", Opcode::MemoryHistoryResp),
        ("memory.related", Opcode::MemoryRelatedReq),
        ("memory.related_resp", Opcode::MemoryRelatedResp),
        ("memory.supersede", Opcode::MemorySupersedeReq),
        ("memory.supersede_resp", Opcode::MemorySupersedeResp),
        ("memory.restore", Opcode::RestoreReq),
        ("memory.restore_resp", Opcode::RestoreResp),
        ("memory.reextract", Opcode::ReextractReq),
        ("memory.reextract_resp", Opcode::ReextractResp),
        ("graph.fetch", Opcode::GraphFetchReq),
        ("graph.fetch_resp", Opcode::GraphFetchResp),
        ("graph.entity_create", Opcode::EntityCreateReq),
        ("graph.entity_create_resp", Opcode::EntityCreateResp),
        ("graph.statement_create", Opcode::StatementCreateReq),
        ("graph.statement_create_resp", Opcode::StatementCreateResp),
        ("graph.relation_create", Opcode::RelationCreateReq),
        ("graph.relation_create_resp", Opcode::RelationCreateResp),
        ("schema.upload", Opcode::SchemaUploadReq),
        ("schema.upload_resp", Opcode::SchemaUploadResp),
        ("schema.drop", Opcode::SchemaDropReq),
        ("schema.drop_resp", Opcode::SchemaDropResp),
        ("procedural.materialize", Opcode::MaterializeProceduralReq),
        (
            "procedural.materialize_resp",
            Opcode::MaterializeProceduralResp,
        ),
        ("graph.entity_get_resp", Opcode::EntityGetResp),
        ("graph.entity_list_resp", Opcode::EntityListResp),
        ("graph.entity_resolve_resp", Opcode::EntityResolveResp),
        ("graph.statement_get_resp", Opcode::StatementGetResp),
        ("graph.statement_list_resp", Opcode::StatementListResp),
        (
            "graph.relation_list_from_resp",
            Opcode::RelationListFromResp,
        ),
        ("cognitive.plan_resp", Opcode::PlanResp),
        ("cognitive.reason_resp", Opcode::ReasonResp),
        ("cognitive.link_resp", Opcode::LinkResp),
        ("txn.begin_resp", Opcode::TxnBeginResp),
        ("txn.commit_resp", Opcode::TxnCommitResp),
        ("txn.abort_resp", Opcode::TxnAbortResp),
        ("capabilities.get_resp", Opcode::GetCapabilitiesResp),
        ("entity.type_list_req", Opcode::EntityTypeListReq),
        ("entity.type_list_resp", Opcode::EntityTypeListResp),
        ("extractor.list_req", Opcode::ExtractorListReq),
        ("extractor.list_resp", Opcode::ExtractorListResp),
        ("registry.space_create", Opcode::SpaceCreateReq),
        ("registry.space_create_resp", Opcode::SpaceCreateResp),
        ("registry.space_list", Opcode::SpaceListReq),
        ("registry.space_list_resp", Opcode::SpaceListResp),
        ("registry.space_status_resp", Opcode::SpaceStatusResp),
        ("registry.space_delete", Opcode::SpaceDeleteReq),
        ("registry.space_delete_resp", Opcode::SpaceDeleteResp),
        ("registry.session_create", Opcode::SessionCreateReq),
        ("registry.session_create_resp", Opcode::SessionCreateResp),
        ("registry.session_list", Opcode::SessionListReq),
        ("registry.session_list_resp", Opcode::SessionListResp),
        ("registry.session_delete", Opcode::SessionDeleteReq),
        ("registry.session_delete_resp", Opcode::SessionDeleteResp),
        ("credential.embed_put", Opcode::EmbedCredentialPutReq),
        ("credential.embed_put_resp", Opcode::EmbedCredentialPutResp),
        ("credential.embed_get", Opcode::EmbedCredentialGetReq),
        ("credential.embed_get_resp", Opcode::EmbedCredentialGetResp),
        ("credential.embed_delete", Opcode::EmbedCredentialDeleteReq),
        (
            "credential.embed_delete_resp",
            Opcode::EmbedCredentialDeleteResp,
        ),
        (
            "admin.list_merge_proposals",
            Opcode::AdminListMergeProposalsReq,
        ),
        (
            "admin.list_merge_proposals_resp",
            Opcode::AdminListMergeProposalsResp,
        ),
        ("admin.approve_merge", Opcode::AdminApproveMergeReq),
        ("admin.approve_merge_resp", Opcode::AdminApproveMergeResp),
        ("admin.reject_merge", Opcode::AdminRejectMergeReq),
        ("admin.reject_merge_resp", Opcode::AdminRejectMergeResp),
        (
            "admin.list_pending_contradictions",
            Opcode::AdminListPendingContradictionsReq,
        ),
        (
            "admin.list_pending_contradictions_resp",
            Opcode::AdminListPendingContradictionsResp,
        ),
        ("subscribe.event", Opcode::SubscribeEvent),
        ("keepalive.pong", Opcode::Pong),
        ("keepalive.server_ping", Opcode::ServerPing),
        ("error", Opcode::Error),
    ]
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------

#[cfg(test)]
fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("conformance")
        .join("corpus")
}

#[derive(Serialize)]
struct ManifestEntry {
    name: String,
    opcode: String,
    kind: String,
    payload_len: usize,
}

#[test]
#[cfg(test)]
fn envelope_roundtrip() {
    for case in single_read_cases() {
        assert!(carries_envelope(case.opcode));
        (case.roundtrip)(&case.bytes).unwrap_or_else(|error| panic!("{}: {error}", case.name));
    }

    let request = RequestBody::EncodeVectorDirect(sample_encode_vector_direct());
    let request_case = req_case("vector", request.clone(), &sample_encode_vector_direct());
    (request_case.roundtrip)(&request_case.bytes).expect("round-trip envelope and vector tail");
    let wrong_request = RequestEnvelope {
        idempotency_key: Some(RID),
        ..RequestEnvelope::default()
    };
    let wrong_request_bytes = encode_request(&request, Some(&wrong_request));
    assert!((request_case.roundtrip)(&wrong_request_bytes)
        .unwrap_err()
        .starts_with("envelope mismatch:"));

    let response = ResponseBody::Encode(sample_encode_response());
    let response_case = resp_case("response", response.clone(), &sample_encode_response());
    (response_case.roundtrip)(&response_case.bytes).expect("round-trip envelope and response");
    let mut wrong_response = response_envelope(&response).expect("operation envelope");
    wrong_response.receipt = Receipt::new(
        Opcode::RecallReq.as_u16(),
        wrong_response.server_request_id,
        ReceiptOutcome::Ok,
    );

    let wrong_response_bytes = encode_response(&response, Some(&wrong_response));
    assert!((response_case.roundtrip)(&wrong_response_bytes)
        .unwrap_err()
        .starts_with("envelope mismatch:"));
    for malformed in [&[0xa1][..], &[0xff][..]] {
        assert!(RequestEnvelope::decode_prefix(malformed).is_err());
        assert!(ResponseEnvelope::decode_prefix(malformed).is_err());
    }
}

#[cfg(test)]
fn wire_map(bytes: &[u8]) -> Cbor {
    ciborium::from_reader(bytes).expect("native CBOR payload")
}

#[cfg(test)]
fn wire_bytes(value: &Cbor) -> Vec<u8> {
    let mut bytes = Vec::new();
    ciborium::into_writer(value, &mut bytes).expect("encode CBOR test payload");
    bytes
}

#[cfg(test)]
fn wire_field<'a>(value: &'a Cbor, key: &str) -> Option<&'a Cbor> {
    value
        .as_map()
        .expect("CBOR map")
        .iter()
        .find(|(field, _)| field.as_text() == Some(key))
        .map(|(_, value)| value)
}

#[cfg(test)]
fn wire_at<'a>(mut value: &'a Cbor, path: &[&str]) -> &'a Cbor {
    for key in path {
        value = wire_field(value, key).unwrap_or_else(|| panic!("missing CBOR key {key}"));
    }
    value
}

#[cfg(test)]
fn wire_rows<'a>(value: &'a Cbor, path: &[&str]) -> &'a [Cbor] {
    wire_at(value, path).as_array().expect("CBOR array")
}

#[cfg(test)]
fn set_wire_field(map: &mut Cbor, path: &[&str], value: Cbor) {
    let (key, rest) = path.split_first().expect("CBOR field path");
    let fields = map.as_map_mut().expect("CBOR map");
    if let Some((_, old)) = fields
        .iter_mut()
        .find(|(field, _)| field.as_text() == Some(*key))
    {
        if rest.is_empty() {
            *old = value;
        } else {
            set_wire_field(old, rest, value);
        }
    } else {
        assert!(rest.is_empty(), "missing CBOR parent {key}");
        fields.push((Cbor::Text((*key).into()), value));
    }
}

#[cfg(test)]
fn with_wire_field(mut map: Cbor, key: &str, value: Cbor) -> Cbor {
    set_wire_field(&mut map, &[key], value);
    map
}

#[cfg(test)]
fn assert_wire_text(map: &Cbor, path: &[&str], text: &str) {
    assert_eq!(wire_at(map, path).as_text(), Some(text), "{path:?}");
}

#[cfg(test)]
fn assert_wire_bytes(map: &Cbor, path: &[&str], bytes: &[u8]) {
    assert_eq!(wire_at(map, path), &Cbor::Bytes(bytes.to_vec()), "{path:?}");
}

#[cfg(test)]
fn assert_malformed<T: std::fmt::Debug>(
    case: &str,
    decoded: Result<T, brain_protocol::ProtocolError>,
) {
    let err = decoded.expect_err(case);
    assert_eq!(err.code(), ErrorCode::MalformedPayload, "{case}: {err}");
}

#[cfg(test)]
fn request_wire(request: RequestBody) -> Cbor {
    let bytes = request.encode();
    assert_eq!(
        RequestBody::decode(request.opcode(), &bytes).unwrap(),
        request
    );
    wire_map(&bytes)
}

#[cfg(test)]
fn response_wire(response: ResponseBody) -> Cbor {
    let bytes = response.encode();
    assert_eq!(
        ResponseBody::decode(response.opcode(), &bytes).unwrap(),
        response
    );
    wire_map(&bytes)
}

#[cfg(test)]
fn golden_request(opcode: Opcode, golden: &[u8]) -> RequestBody {
    let (_, body) = RequestEnvelope::decode_prefix(golden).expect("golden request envelope");
    RequestBody::decode(opcode, body).expect("golden request body")
}

#[cfg(test)]
fn golden_response(opcode: Opcode, golden: &[u8]) -> ResponseBody {
    let (_, body) = ResponseEnvelope::decode_prefix(golden).expect("golden response envelope");
    ResponseBody::decode(opcode, body).expect("golden response body")
}

#[test]
fn checked_relationship_conformance_pins_request_selectors() {
    let RequestBody::Recall(mut recall) = golden_request(
        Opcode::RecallReq,
        include_bytes!("conformance/corpus/req_recall.bin"),
    ) else {
        panic!("expected RECALL request");
    };
    recall.resolved_cell = None;
    recall.claims_cursor.clear();
    for (want, value) in [
        (WantWire::Checked, 4),
        (WantWire::CheckedList, 5),
        (WantWire::CheckedCount, 6),
    ] {
        recall.want = Some(want);
        assert_eq!(
            wire_field(&request_wire(RequestBody::Recall(recall.clone())), "want"),
            Some(&Cbor::Integer(value.into()))
        );
    }
}

#[test]
fn checked_relationship_conformance_pins_full_width_sources_and_rejects_overflow() {
    use brain_protocol::ops::memory::{CheckedAnswerWire, CheckedSourcesWire, MAX_CHECKED_SOURCES};

    let golden = include_bytes!("conformance/corpus/resp_recall.bin");
    let (envelope, old_body) = ResponseEnvelope::decode_prefix(golden).unwrap();
    let response = golden_response(Opcode::RecallResp, golden);
    assert_eq!(response.encode(), old_body);
    assert_eq!(encode_response(&response, Some(&envelope)), golden);
    assert!(wire_field(&wire_map(old_body), "checked_answer").is_none());
    let ResponseBody::Recall(mut recall) = response else {
        panic!("expected RECALL response");
    };
    let source = [0xa7; 16];
    let source_id = u128::from_be_bytes(source);
    recall.memories.truncate(1);
    recall.memories[0].memory_id = source_id;
    recall.cumulative_count = 1;
    recall.checked_answer = Some(Box::new(CheckedAnswerWire::Count {
        count: 2,
        sources: CheckedSourcesWire::new(vec![source_id]).unwrap(),
    }));
    let mut encoded = response_wire(ResponseBody::Recall(recall));
    let mut expected = b"\xa3\x66status\x65count\x65count\x02\x67sources\x81\xc2\x50".to_vec();
    expected.extend(source);
    assert_eq!(wire_bytes(wire_at(&encoded, &["checked_answer"])), expected);

    set_wire_field(
        &mut encoded,
        &["checked_answer", "sources"],
        Cbor::Array(vec![Cbor::Integer(1.into()); MAX_CHECKED_SOURCES + 1]),
    );
    let error = ResponseBody::decode(Opcode::RecallResp, &wire_bytes(&encoded)).unwrap_err();
    assert_eq!(error.code(), ErrorCode::MalformedPayload);
}

#[test]
fn multihop_native_contract_roundtrip() {
    for golden in [
        include_bytes!("conformance/corpus/req_recall.bin").as_slice(),
        include_bytes!("conformance/corpus/req_recall_act_as.bin").as_slice(),
    ] {
        let request = golden_request(Opcode::RecallReq, golden);
        let RequestBody::Recall(recall) = &request else {
            panic!("expected RECALL request");
        };
        assert_eq!(recall.event_operator, None);
        assert!(wire_field(&request_wire(request), "event_operator").is_none());
    }

    let RequestBody::Recall(mut request) = golden_request(
        Opcode::RecallReq,
        include_bytes!("conformance/corpus/req_recall_act_as.bin"),
    ) else {
        panic!("expected RECALL request");
    };
    request.act_as = None;
    request.cue_text.clear();
    request.subject_name.clear();
    multihop_diagnostic_matrix();
    let mut request = multihop_event_request_matrix(request);
    let mut response = multihop_event_result_matrix();

    let cursor_array = Cbor::Array(vec![Cbor::Integer(0xa5u8.into()); EVENT_CURSOR_BYTES.len()]);
    set_wire_field(
        &mut request,
        &["event_operator", "cursor"],
        cursor_array.clone(),
    );
    set_wire_field(
        &mut response,
        &["event_result", "next_cursor"],
        cursor_array,
    );
    let request_error = RequestBody::decode(Opcode::RecallReq, &wire_bytes(&request)).err();
    let response_error = ResponseBody::decode(Opcode::RecallResp, &wire_bytes(&response)).err();
    assert_eq!(
        [
            request_error.map(|err| err.code()),
            response_error.map(|err| err.code())
        ],
        [Some(ErrorCode::MalformedPayload); 2],
        "the request cursor and response cursor require CBOR byte strings"
    );
}

/// Every trace lane keeps the snake_case wire name the frame layouts list;
/// the answered-question lane is `hype`, apart from `statement_vector`.
#[test]
fn recall_trace_lanes_keep_their_wire_names() {
    use brain_protocol::ops::memory::RecallTraceLane;
    for (lane, name) in [
        (RecallTraceLane::Semantic, "semantic"),
        (RecallTraceLane::MemoryLexical, "memory_lexical"),
        (RecallTraceLane::StatementLexical, "statement_lexical"),
        (RecallTraceLane::StatementVector, "statement_vector"),
        (RecallTraceLane::Hype, "hype"),
        (RecallTraceLane::StatementSubject, "statement_subject"),
        (RecallTraceLane::ReverseIndex, "reverse_index"),
        (RecallTraceLane::TypedGraph, "typed_graph"),
        (RecallTraceLane::OccurrenceWalk, "occurrence_walk"),
        (RecallTraceLane::Coverage, "coverage"),
        (RecallTraceLane::Hydration, "hydration"),
    ] {
        let mut bytes = Vec::new();
        ciborium::into_writer(&lane, &mut bytes).unwrap();
        assert_eq!(wire_map_text(&bytes), name);
        assert_eq!(
            ciborium::from_reader::<RecallTraceLane, _>(bytes.as_slice()).unwrap(),
            lane
        );
    }
}

#[cfg(test)]
fn wire_map_text(bytes: &[u8]) -> String {
    let value: Cbor = ciborium::from_reader(bytes).unwrap();
    value.as_text().unwrap().to_owned()
}

#[test]
fn inspect_continuations_round_trip_as_bytes_and_require_a_valid_token() {
    let request = golden_request(
        Opcode::MemoryInspectReq,
        include_bytes!("conformance/corpus/req_memory_inspect_page.bin"),
    );
    let wire = request_wire(request);
    assert_eq!(wire_at(&wire, &["limit"]).as_integer(), Some(2.into()));
    let token = wire_at(&wire, &["cursors", "assertions"])
        .as_bytes()
        .unwrap();
    assert_eq!(token.len(), 52);

    let response = golden_response(
        Opcode::MemoryInspectResp,
        include_bytes!("conformance/corpus/resp_memory_inspect_page.bin"),
    );
    let response = response_wire(response);
    let page = wire_at(&response, &["assertion_inspect", "assertions"]);
    assert_wire_bytes(page, &["next"], token);
    assert_eq!(wire_at(page, &["total"]).as_integer(), Some(2.into()));
    assert_eq!(wire_rows(page, &["rows"]).len(), 1);
    let receipt = wire_at(&response, &["assertion_inspect", "receipt"]);
    let outcomes = wire_at(receipt, &["compose", "completed", "outcomes"]);
    assert_wire_bytes(
        outcomes,
        &["next"],
        wire_at(&wire, &["cursors", "compose_outcomes"])
            .as_bytes()
            .unwrap(),
    );
    assert!(wire_field(outcomes, "returned").is_none());
    let last = wire_at(receipt, &["admit", "completed", "outcomes"]);
    assert!(wire_field(last, "next").is_none());

    let mut damaged = token.clone();
    damaged[51] ^= 1;
    for (case, invalid) in [
        ("empty cursor", Cbor::Bytes(Vec::new())),
        ("corrupted cursor", Cbor::Bytes(damaged)),
        (
            "array cursor",
            Cbor::Array(token.iter().copied().map(Cbor::from).collect()),
        ),
    ] {
        let mut malformed = wire.clone();
        set_wire_field(&mut malformed, &["cursors", "assertions"], invalid);
        let mut bytes = Vec::new();
        ciborium::into_writer(&malformed, &mut bytes).unwrap();
        assert_malformed(case, RequestBody::decode(Opcode::MemoryInspectReq, &bytes));
    }
}

#[test]
fn memories_lifecycle_wire() {
    use brain_protocol::{
        ForgetMode, ForgottenEvent, LaggedEvent, LifecycleEvent, LifecycleState, LiveLaggedEvent,
        MemoryHistoryResponse, MemoryRelatedRequest, ReextractOutcome, ReextractResponse,
        RestoreOutcome, RestoreResponse, RestoredEvent, SubscriptionCursor,
        SubscriptionJournalEvent, SupersededEvent,
    };
    use ciborium::Value;

    for case in memory_lifecycle_cases() {
        let fixture = fs::read(corpus_dir().join(format!("{}.bin", case.name)))
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(fixture, case.bytes, "{}: golden bytes", case.name);
        (case.roundtrip)(&fixture).unwrap_or_else(|error| panic!("{}: {error}", case.name));

        if case.kind == Kind::Request {
            let (_, payload) = RequestEnvelope::decode_prefix(&fixture).expect("request envelope");
            assert!(
                RequestBody::decode(Opcode::RecallReq, payload).is_err(),
                "{}",
                case.name
            );
            assert!(
                RequestBody::decode(case.opcode, &payload[..payload.len() - 1]).is_err(),
                "{}",
                case.name
            );
        } else {
            let payload = if case.opcode == Opcode::SubscribeEvent {
                &fixture[..]
            } else {
                ResponseEnvelope::decode_prefix(&fixture)
                    .expect("response envelope")
                    .1
            };
            assert!(
                ResponseBody::decode(Opcode::Error, payload).is_err(),
                "{}",
                case.name
            );
            assert!(
                ResponseBody::decode(case.opcode, &payload[..payload.len() - 1]).is_err(),
                "{}",
                case.name
            );
        }
    }

    let related = MemoryRelatedRequest {
        memory_id: LIFECYCLE_MEMORY_ID,
        limit: 1,
        group: None,
        cursor: vec![0xff],
        act_as: None,
    };
    let invalid = RequestBody::MemoryRelated(related.clone());
    assert!(RequestBody::decode(invalid.opcode(), &invalid.encode()).is_err());
    let first_page = RequestBody::MemoryRelated(MemoryRelatedRequest {
        cursor: Vec::new(),
        ..related
    });
    assert_eq!(
        RequestBody::decode(first_page.opcode(), &first_page.encode()).expect("first page"),
        first_page,
    );

    for (body, tag) in [
        (
            ResponseBody::Restore(RestoreResponse {
                memory_id: LIFECYCLE_MEMORY_ID,
                outcome: RestoreOutcome::AlreadyActive,
            }),
            "already_active",
        ),
        (
            ResponseBody::Reextract(ReextractResponse {
                memory_id: LIFECYCLE_MEMORY_ID,
                outcome: ReextractOutcome::AlreadyExtracted,
                write_lsn: 45,
            }),
            "already_extracted",
        ),
        (
            ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(
                SubscriptionJournalEvent::Restored(RestoredEvent {
                    cursor: SubscriptionCursor {
                        generation: SPACE,
                        position: 45,
                    },
                    memory_id: LIFECYCLE_MEMORY_ID,
                }),
            )),
            "restored",
        ),
    ] {
        assert_lifecycle_response_tag(&body, tag);
    }

    let cursor = SubscriptionCursor {
        generation: SPACE,
        position: 45,
    };
    let memory_id = Some(LIFECYCLE_MEMORY_ID);
    let history_changed = LifecycleEvent {
        cursor,
        memory_id,
        write_lsn: 45,
        member: 0,
        attempt: 0,
        state: LifecycleState::HistoryChanged { ordinal: 1 },
    };
    fn field<'a>(value: &'a Value, name: &str) -> Option<&'a Value> {
        value
            .as_map()
            .expect("CBOR map")
            .iter()
            .find(|(key, _)| key.as_text() == Some(name))
            .map(|(_, value)| value)
    }
    for (journal, expected_id) in [
        (
            SubscriptionJournalEvent::Lifecycle(history_changed),
            memory_id,
        ),
        (
            SubscriptionJournalEvent::Superseded(SupersededEvent {
                cursor,
                memory_id: LIFECYCLE_MEMORY_ID,
                superseded_by: brain_core::MemoryId::pack(7, 43, 1).raw(),
            }),
            memory_id,
        ),
        (
            SubscriptionJournalEvent::Forgotten(ForgottenEvent {
                cursor,
                memory_id: LIFECYCLE_MEMORY_ID,
                mode: ForgetMode::Hard,
            }),
            memory_id,
        ),
        (
            SubscriptionJournalEvent::Restored(RestoredEvent {
                cursor,
                memory_id: LIFECYCLE_MEMORY_ID,
            }),
            memory_id,
        ),
        (
            SubscriptionJournalEvent::Lagged(LaggedEvent {
                cursor,
                first_missed: 44,
                last_missed: 45,
            }),
            None,
        ),
        (
            SubscriptionJournalEvent::LiveLagged(LiveLaggedEvent { cursor, missed: 7 }),
            None,
        ),
        (
            SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                memory_id: None,
                ..history_changed
            }),
            None,
        ),
    ] {
        let body = ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(journal));
        let payload = body.encode();
        let decoded = ResponseBody::decode(body.opcode(), &payload).expect("decode journal event");
        assert_eq!(decoded, body);
        let ResponseBody::SubscribeEvent(event) = decoded else {
            panic!("expected subscription event");
        };
        assert_eq!(event.memory_id, expected_id, "{journal:?}");
        assert_eq!(event.journal.as_deref(), Some(&journal));

        let map: Value = ciborium::from_reader(payload.as_slice()).expect("decode CBOR map");
        assert_eq!(
            field(&map, "memory_id").is_some(),
            expected_id.is_some(),
            "{journal:?}"
        );
        if matches!(journal, SubscriptionJournalEvent::Lifecycle(_)) {
            let journal_map = field(&map, "journal").expect("journal");
            let data = field(journal_map, "data").expect("journal data");
            assert_eq!(
                field(data, "memory_id").is_some(),
                expected_id.is_some(),
                "{journal:?}"
            );
        }
    }

    let terminal_page = ResponseBody::MemoryHistory(MemoryHistoryResponse {
        items: Vec::new(),
        next_cursor: Vec::new(),
        truncated_before: None,
    });
    assert_eq!(
        ResponseBody::decode(terminal_page.opcode(), &terminal_page.encode())
            .expect("terminal page"),
        terminal_page,
    );

    for (case, tag) in memory_lifecycle_error_cases() {
        let fixture = fs::read(corpus_dir().join(format!("{}.bin", case.name)))
            .unwrap_or_else(|error| panic!("{}: {error}", case.name));
        assert_eq!(fixture, case.bytes, "{}: golden bytes", case.name);
        (case.roundtrip)(&fixture).unwrap_or_else(|error| panic!("{}: {error}", case.name));
        let (_, payload) = ResponseEnvelope::decode_prefix(&fixture).expect("error envelope");
        assert_unknown_lifecycle_tag_rejected(case.opcode, payload.to_vec(), tag);
    }
}

fn memory_lifecycle_error_cases() -> impl Iterator<Item = (Case, &'static str)> {
    use brain_protocol::error::MemoryLifecycleReason;

    [
        (
            "resp_error_lifecycle_already_superseded",
            MemoryLifecycleReason::AlreadySuperseded,
            "already_superseded",
        ),
        (
            "resp_error_lifecycle_forgotten",
            MemoryLifecycleReason::Forgotten,
            "forgotten",
        ),
        (
            "resp_error_lifecycle_hard_forgotten",
            MemoryLifecycleReason::HardForgotten,
            "hard_forgotten",
        ),
        (
            "resp_error_lifecycle_restore_window_closed",
            MemoryLifecycleReason::RestoreWindowClosed,
            "restore_window_closed",
        ),
    ]
    .into_iter()
    .map(|(name, reason, tag)| {
        let error = ErrorResponse {
            code: ErrorCodeWire::TransactionConflict,
            category: ErrorCategoryWire::from(ErrorCategory::Conflict),
            message: "memory lifecycle conflict".into(),
            details: Some(ErrorDetails {
                field: None,
                expected: None,
                actual: None,
                lifecycle_reason: Some(reason),
            }),
            retry_after_ms: None,
        };
        (
            resp_case(name, ResponseBody::Error(error.clone()), &error),
            tag,
        )
    })
}

#[cfg(test)]
fn assert_lifecycle_response_tag(body: &ResponseBody, tag: &str) {
    let payload = body.encode();
    assert_eq!(
        &ResponseBody::decode(body.opcode(), &payload).expect("decode lifecycle response"),
        body,
    );
    assert_unknown_lifecycle_tag_rejected(body.opcode(), payload, tag);
}

#[cfg(test)]
fn assert_unknown_lifecycle_tag_rejected(opcode: Opcode, mut payload: Vec<u8>, tag: &str) {
    let tag_offset = payload
        .windows(tag.len())
        .position(|window| window == tag.as_bytes())
        .unwrap_or_else(|| panic!("missing wire discriminator {tag}"));
    payload[tag_offset] = b'!';
    assert!(ResponseBody::decode(opcode, &payload).is_err(), "{tag}");
}

#[cfg(test)]
fn trace_sample<T>(observed: u64, rows: Vec<T>) -> TraceSection<T> {
    TraceSection {
        observed,
        truncated: observed > rows.len() as u64,
        rows,
    }
}

#[test]
fn compose_refusals_and_admission_diagnostics_roundtrip_with_stable_wire_names() {
    use brain_core::nodes::assertion_derivation::{
        AdmissionDiagnostic, AdmissionDiagnosticKind, ComposeReason, ComposeRefusal,
    };
    use brain_protocol::ops::assertion_read::AdmissionDiagnosticView;

    let row = ComposeReceiptRowView {
        ordinal: 2,
        outcome: ComposeDisposition::Refused(ComposeRefusal::new(
            ComposeReason::QuoteNotFound,
            "facts[1].roles[0].quote".parse().unwrap(),
        )),
        time_path: None,
    };
    let mut bytes = Vec::new();
    ciborium::into_writer(&row, &mut bytes).unwrap();
    let wire = wire_map(&bytes);
    assert_wire_text(&wire, &["outcome", "rejected", "reason"], "quote_not_found");
    assert_wire_text(
        &wire,
        &["outcome", "rejected", "path"],
        "facts[1].roles[0].quote",
    );
    assert_eq!(
        ciborium::from_reader::<ComposeReceiptRowView, _>(bytes.as_slice()).unwrap(),
        row
    );
    let invalid = with_wire_field(wire, "time_path", Cbor::Text("time.bad_field".into()));
    bytes.clear();
    ciborium::into_writer(&invalid, &mut bytes).unwrap();
    assert!(ciborium::from_reader::<ComposeReceiptRowView, _>(bytes.as_slice()).is_err());

    for (kind, wire_reason, path) in [
        (
            AdmissionDiagnosticKind::SlotQuoteNotFound,
            "slot_quote_not_found",
            "facts[1].roles[4].quote",
        ),
        (
            AdmissionDiagnosticKind::SlotQuoteAmbiguous,
            "slot_quote_ambiguous",
            "facts[1].roles[4].quote",
        ),
        (
            AdmissionDiagnosticKind::TimeInvalidEdtf,
            "time_invalid_edtf",
            "facts[1].time.value",
        ),
        (
            AdmissionDiagnosticKind::TimePrecisionMismatch,
            "time_precision_mismatch",
            "facts[1].time.anchor",
        ),
        (
            AdmissionDiagnosticKind::TimeDurationMismatch,
            "time_duration_mismatch",
            "facts[1].time.value",
        ),
        (
            AdmissionDiagnosticKind::TimeActualAfterCreatedAt,
            "time_actual_after_created_at",
            "facts[1].time.value",
        ),
        (
            AdmissionDiagnosticKind::TimeUnsplitRange,
            "time_unsplit_range",
            "facts[1].time.value",
        ),
        (
            AdmissionDiagnosticKind::TimeYearFromReference,
            "time_year_from_reference",
            "facts[1].time.value",
        ),
        (
            AdmissionDiagnosticKind::UngroundedValue,
            "ungrounded_value",
            "facts[1].roles[0].value",
        ),
        (
            AdmissionDiagnosticKind::ReplacedValueDenied,
            "replaced_value_denied",
            "facts[1].polarity",
        ),
        (
            AdmissionDiagnosticKind::AgentDesignationIgnored,
            "agent_designation_ignored",
            "facts[1].roles[0].name",
        ),
        (
            AdmissionDiagnosticKind::TimeInvalidRecurrence,
            "time_invalid_recurrence",
            "facts[1].time.rule",
        ),
        (
            AdmissionDiagnosticKind::TimeRecurringPoint,
            "time_recurring_point",
            "facts[1].value_time.value",
        ),
        (
            AdmissionDiagnosticKind::SameAsMalformed,
            "same_as_malformed",
            "facts[1].roles[2].same_as",
        ),
        (
            AdmissionDiagnosticKind::SameAsNoEntity,
            "same_as_no_entity",
            "facts[1].roles[2].same_as",
        ),
    ] {
        let diagnostic = AdmissionDiagnosticView(AdmissionDiagnostic {
            ordinal: 2,
            kind,
            path: Some(path.parse().unwrap()),
        });
        bytes.clear();
        ciborium::into_writer(&diagnostic, &mut bytes).unwrap();
        let wire = wire_map(&bytes);
        assert_wire_text(&wire, &["kind"], wire_reason);
        assert_wire_text(&wire, &["path"], path);
        assert_eq!(
            ciborium::from_reader::<AdmissionDiagnosticView, _>(bytes.as_slice()).unwrap(),
            diagnostic
        );
        let invalid = with_wire_field(wire, "path", Cbor::Null);
        bytes.clear();
        ciborium::into_writer(&invalid, &mut bytes).unwrap();
        assert!(ciborium::from_reader::<AdmissionDiagnosticView, _>(bytes.as_slice()).is_err());
    }
}

#[test]
fn a_fact_relating_a_mention_to_itself_is_dropped_as_self_relation_on_the_wire() {
    let row = AdmitReceiptRowView {
        ordinal: 3,
        disposition: AdmissionDisposition::Dropped(AdmissionReason::SelfRelation),
    };
    let mut bytes = Vec::new();
    ciborium::into_writer(&row, &mut bytes).unwrap();
    let wire = wire_map(&bytes);
    assert_wire_text(&wire, &["disposition", "dropped"], "self_relation");
    assert_eq!(
        ciborium::from_reader::<AdmitReceiptRowView, _>(bytes.as_slice()).unwrap(),
        row
    );
}

#[test]
fn designation_refusals_and_opened_roles_roundtrip_with_stable_wire_names() {
    use brain_core::nodes::assertion_derivation::{
        ComposeRefusal, DesignationFailure, RefusalDetail, RefusedRole,
    };

    // Ops log "pump P-7 lost pressure", a described role cited nowhere.
    let row = ComposeReceiptRowView {
        ordinal: 4,
        outcome: ComposeDisposition::Refused(ComposeRefusal::unresolved(
            "facts[4].roles[0]".parse().unwrap(),
            RefusalDetail::Role(RefusedRole::new(
                RefusedWords::new("lose"),
                StructuralSlot::Subject,
                ReferenceLabel::Described,
                RefusedWords::new("pump P-7"),
                DesignationFailure::Uncited,
            )),
        )),
        time_path: None,
    };
    let mut bytes = Vec::new();
    ciborium::into_writer(&row, &mut bytes).unwrap();
    let wire = wire_map(&bytes);
    assert_wire_text(
        &wire,
        &["outcome", "rejected", "reason"],
        "invalid_reference",
    );
    let detail = wire_at(&wire, &["outcome", "rejected", "detail"]);
    assert_wire_text(detail, &["kind"], "role");
    assert_wire_text(detail, &["relation"], "lose");
    assert_wire_text(detail, &["slot"], "subject");
    assert_wire_text(detail, &["label"], "described");
    assert_wire_text(detail, &["words"], "pump P-7");
    assert_wire_text(detail, &["cause"], "uncited");
    assert_eq!(
        ciborium::from_reader::<ComposeReceiptRowView, _>(bytes.as_slice()).unwrap(),
        row
    );

    for (key, key_name, words, cause, cause_name) in [
        // Court record "the presiding judge recused", no identity declared.
        (
            Some(ReferentKeyKind::Description),
            Some("description"),
            "presiding judge",
            PlacementFailure::NoIdentity,
            "no_identity",
        ),
        // Clinical note naming "Dr. Øyvind Sæther", whom the context contradicts.
        (
            Some(ReferentKeyKind::Name),
            Some("name"),
            "Dr. Øyvind Sæther",
            PlacementFailure::Contradicted,
            "contradicted",
        ),
        // Chat "They are so cute", kept as its words.
        (
            None,
            None,
            "They",
            PlacementFailure::NoReferent,
            "no_referent",
        ),
    ] {
        let opened = OpenedRoleView(OpenedRole {
            ordinal: 1,
            opening: RoleOpening::new(
                "facts[1].roles[1]".parse().unwrap(),
                StructuralSlot::Object,
                ReferenceLabel::Described,
                key,
                RefusedWords::exact(words),
                cause,
            ),
        });
        bytes.clear();
        ciborium::into_writer(&opened, &mut bytes).unwrap();
        let wire = wire_map(&bytes);
        assert_wire_text(&wire, &["path"], "facts[1].roles[1]");
        assert_wire_text(&wire, &["slot"], "object");
        assert_wire_text(&wire, &["label"], "described");
        assert_wire_text(&wire, &["words"], words);
        assert_wire_text(&wire, &["cause"], cause_name);
        match key_name {
            Some(name) => assert_wire_text(&wire, &["key"], name),
            None => assert_eq!(wire_at(&wire, &["key"]), &Cbor::Null),
        }
        assert_eq!(
            ciborium::from_reader::<OpenedRoleView, _>(bytes.as_slice()).unwrap(),
            opened
        );
        if key.is_some() {
            let keyless = with_wire_field(wire, "words", Cbor::Null);
            bytes.clear();
            ciborium::into_writer(&keyless, &mut bytes).unwrap();
            assert!(ciborium::from_reader::<OpenedRoleView, _>(bytes.as_slice()).is_err());
        }
    }
}

#[cfg(test)]
fn multihop_diagnostic_matrix() {
    let mut inspect = golden_request(
        Opcode::MemoryInspectReq,
        include_bytes!("conformance/corpus/req_memory_inspect.bin"),
    );
    assert!(wire_field(&request_wire(inspect.clone()), "trace").is_none());
    let RequestBody::MemoryInspect(inspect_request) = &mut inspect else {
        panic!("expected MEMORY_INSPECT request");
    };
    assert!(!inspect_request.trace);
    inspect_request.trace = true;
    assert_eq!(
        wire_field(&request_wire(inspect), "trace"),
        Some(&Cbor::Bool(true))
    );

    let untraced = golden_response(
        Opcode::RecallResp,
        include_bytes!("conformance/corpus/resp_recall.bin"),
    );
    let untraced = response_wire(untraced);
    for key in ["trace", "event_result"] {
        assert!(wire_field(&untraced, key).is_none(), "{key}");
    }

    let ResponseBody::Recall(mut recall) = golden_response(
        Opcode::RecallResp,
        include_bytes!("conformance/corpus/resp_recall_trace.bin"),
    ) else {
        panic!("expected traced RECALL response");
    };
    let baseline = response_wire(ResponseBody::Recall(recall.clone()));
    assert!(wire_field(wire_at(&baseline, &["trace", "diagnostics"]), "multihop").is_none());

    let span = TraceSpan::new(2, 9).unwrap();
    let citation = TraceCitation {
        memory_id: mid(),
        span,
    };
    recall.trace.as_mut().unwrap().diagnostics.multihop = Some(MultihopRecallTrace {
        identity: RecallTraceIdentity {
            build_id: "build".into(),
            query_id: ServerRequestId(u128::from_be_bytes(RID)),
            namespace_id: RID,
            space_id: SPACE,
            generation_id: FP,
            records_frontier: 73,
            overlay: Some(RecallTraceOverlay {
                transaction_id: SID,
                frontier: 79,
            }),
        },
        slots: None,
        clauses: None,
        lanes: None,
        dispositions: None,
        ranks: None,
        coverage: None,
        hydration: Some(trace_sample(
            2,
            vec![RecallTraceHydration {
                window_anchor_id: mid(),
                outcome: RecallTraceHydrationOutcome::Returned,
                tokens_used: 13,
                witnesses: Some(trace_sample(1, vec![citation])),
            }],
        )),
    });
    let traced = response_wire(ResponseBody::Recall(recall));
    let multihop = wire_at(&traced, &["trace", "diagnostics", "multihop"]);
    assert_wire_bytes(multihop, &["identity", "generation_id"], &FP);
    assert_eq!(
        wire_at(multihop, &["hydration", "truncated"]),
        &Cbor::Bool(true)
    );
    assert!(wire_field(multihop, "slots").is_none());

    let mut inspect = sample_memory_inspect_response();
    let baseline = response_wire(ResponseBody::MemoryInspect(Box::new(
        MemoryInspectResponse {
            source_context: None,
            assertion_inspect: None,
            ..inspect.clone()
        },
    )));
    assert!(wire_field(&baseline, "diagnostics").is_none());
    assert!(wire_field(&baseline, "source_context").is_none());
    assert!(wire_field(&baseline, "assertion_inspect").is_none());
    assert!(wire_field(wire_at(&baseline, &["artifact"]), "receipt").is_none());
    inspect.diagnostics = Some(MemoryInspectDiagnostics {
        derivation_timing: Some(brain_protocol::ops::memory::InspectDerivationTiming {
            stages: vec![brain_protocol::ops::memory::InspectDerivationStage {
                stage: brain_core::derivation_timing::Stage::ComposeFirstByte,
                outcome: brain_core::derivation_timing::Outcome::Deadline,
                elapsed_ns: 300_000_000_000,
            }],
            compose_usage: Some(brain_protocol::ops::memory::InspectComposeUsage {
                input: 15,
                cached_input: 7,
                output: 3,
                reasoning: 2,
            }),
        }),
        occurrences: Some(trace_sample(
            1,
            vec![InspectOccurrence {
                citation: TraceCitation {
                    memory_id: INSPECT_MEMORY.raw(),
                    ..citation
                },
                local_id: 3,
                canonical_id: TraceOccurrenceId {
                    memory_id: INSPECT_MEMORY.raw(),
                    local_id: 1,
                },
                event_id: Some(FP),
                kind: InspectOccurrenceKind::Occurrence,
                predicate_id: Some(17),
                created_at: Some(civil_created_at()),
                promoted_assertion: None,
                mentions: None,
            }],
        )),
        sieve: Some(trace_sample(
            1,
            vec![InspectSieve {
                projection: InspectProjection::Relationships,
                reason: InspectSieveReason::Pending,
                count: 1,
            }],
        )),
        ..Default::default()
    });
    let receipt = inspect
        .assertion_inspect
        .as_mut()
        .unwrap()
        .receipt
        .as_mut()
        .unwrap();
    let ComposeReceiptView::Completed { outcomes, .. } = &mut receipt.compose else {
        panic!("fixture composition completed");
    };
    let mut compose_rows = outcomes.rows().to_vec();
    compose_rows.push(ComposeReceiptRowView {
        ordinal: 2,
        outcome: ComposeDisposition::Decoded,
        time_path: None,
    });
    *outcomes = InspectPage::new(compose_rows, 2, None).unwrap();
    let AdmitReceiptView::Completed { outcomes, .. } = &mut receipt.admit else {
        panic!("fixture admission completed");
    };
    let mut admit_rows = outcomes.rows().to_vec();
    admit_rows.push(AdmitReceiptRowView {
        ordinal: 2,
        disposition: AdmissionDisposition::Dropped(AdmissionReason::InvalidRoleShape),
    });
    *outcomes = InspectPage::new(admit_rows, 2, None).unwrap();
    let inspected = response_wire(ResponseBody::MemoryInspect(Box::new(inspect)));
    let timing = wire_at(&inspected, &["diagnostics", "derivation_timing"]);
    let stage = &wire_rows(timing, &["stages"])[0];
    assert_wire_text(stage, &["stage"], "compose_first_byte");
    assert_wire_text(stage, &["outcome"], "deadline");
    assert_eq!(
        wire_at(stage, &["elapsed_ns"]).as_integer(),
        Some(300_000_000_000_u64.into())
    );
    assert_eq!(
        wire_at(timing, &["compose_usage", "reasoning"]).as_integer(),
        Some(2.into())
    );
    let assertion_inspect = wire_at(&inspected, &["assertion_inspect"]);
    let assertion = &wire_rows(assertion_inspect, &["assertions", "rows"])[0];
    assert_wire_text(assertion, &["predicate", "base_form"], "work");
    assert_wire_text(assertion, &["predicate", "definition"], "perform work");
    assert_wire_text(assertion, &["text"], INSPECT_FACT);
    assert_eq!(
        wire_at(assertion, &["span", "start"]).as_integer(),
        Some(0.into())
    );
    assert_eq!(
        wire_at(assertion, &["span", "end"]).as_integer(),
        Some((INSPECT_TEXT.len() as u32).into())
    );
    assert!(wire_field(assertion, "evidence").is_none());
    assert_wire_bytes(
        assertion,
        &["schema_generation_id"],
        STORED_SCHEMA_GENERATION.as_bytes(),
    );
    assert_wire_bytes(
        assertion_inspect,
        &["receipt", "schema_generation_id"],
        STORED_SCHEMA_GENERATION.as_bytes(),
    );
    let occurrence = &wire_rows(&inspected, &["diagnostics", "occurrences", "rows"])[0];
    assert_wire_bytes(occurrence, &["event_id"], &FP);

    let encode = sample_encode_response_trace();
    let encode_map = response_wire(ResponseBody::Encode(encode.clone()));
    let stages = wire_rows(&encode_map, &["trace", "stages"]);
    let extractor = stages
        .iter()
        .position(|stage| wire_field(stage, "name").and_then(Cbor::as_text) == Some("extractor"))
        .unwrap();
    assert!(wire_field(wire_at(&stages[extractor], &["artifact"]), "receipt").is_none());
    let receipt = wire_at(assertion_inspect, &["receipt"]);
    let candidate = &wire_rows(receipt, &["admit", "completed", "outcomes", "rows"])[1];
    assert_eq!(
        wire_at(candidate, &["ordinal"]).as_integer(),
        Some(2.into())
    );
    assert_wire_text(candidate, &["disposition", "dropped"], "invalid_role_shape");
}

#[cfg(test)]
const EVENT_PAGE_CEILING: u32 = 1_000;
#[cfg(test)]
const EVENT_CURSOR_BYTES: [u8; 57] = [0xa5; 57];

#[cfg(test)]
fn multihop_event_request_matrix(request: RecallRequest) -> Cbor {
    let entity = EntityId::from_bytes(EID);
    let other = EntityId::from_bytes(SID);
    let predicate = PredicateId::from(0x1234_5678);
    let operand = EventOperandWire::new([entity, other, entity], [predicate, predicate]).unwrap();
    let projection = EventProjectionWire::Value {
        schema_type: Some(EntityTypeId::from(0x8765_4321)),
    };
    let encode_operator = |operator| {
        let request = RecallRequest {
            event_operator: Some(operator),
            time_window: None,
            ..request.clone()
        };
        validate_event_operator(&request, EVENT_PAGE_CEILING).unwrap();
        request_wire(RequestBody::Recall(request))
    };

    let list = encode_operator(EventOperatorWire::List {
        operand: operand.clone(),
        projection: EventProjectionWire::EventId {},
        cursor: None,
        page_size: None,
    });
    let event = wire_at(&list, &["event_operator"]);
    assert_wire_text(event, &["op"], "list");
    assert_wire_text(event, &["projection", "kind"], "event_id");
    assert!(wire_field(event, "cursor").is_none());
    assert!(wire_field(event, "page_size").is_none());
    let entity_ids = wire_at(event, &["operand", "entity_ids"]);
    assert_eq!(
        entity_ids,
        &Cbor::Array(vec![Cbor::Bytes(EID.to_vec()), Cbor::Bytes(SID.to_vec())])
    );
    assert_eq!(
        wire_at(event, &["operand", "predicate_ids"]),
        &Cbor::Array(vec![Cbor::Integer(0x1234_5678u32.into())])
    );
    let mut repeated = list.clone();
    set_wire_field(
        &mut repeated,
        &["event_operator", "operand", "entity_ids"],
        Cbor::Array(
            [
                vec![Cbor::Bytes(EID.to_vec()); 32],
                vec![Cbor::Bytes(SID.to_vec())],
            ]
            .concat(),
        ),
    );
    assert_eq!(
        decode_event_request(&wire_bytes(&repeated)),
        decode_event_request(&wire_bytes(&list))
    );

    let count = encode_operator(EventOperatorWire::CountDistinct {
        operand: operand.clone(),
        projection,
    });
    let event = wire_at(&count, &["event_operator"]);
    assert_wire_text(event, &["op"], "count_distinct");
    assert_wire_text(event, &["projection", "kind"], "value");
    assert_eq!(
        wire_at(event, &["projection", "schema_type"]),
        &Cbor::Integer(0x8765_4321u32.into())
    );
    for (key, value) in [
        ("cursor", Cbor::Bytes(EVENT_CURSOR_BYTES.to_vec())),
        ("page_size", Cbor::Integer(1u32.into())),
    ] {
        assert_bad_event_request(&count, &[key], value);
    }

    let intersect = encode_operator(EventOperatorWire::Intersect {
        operands: vec![operand.clone(), EventOperandWire::new([other], []).unwrap()],
        projection,
        cursor: Some(EVENT_CURSOR_BYTES.to_vec().into()),
        page_size: Some(EVENT_PAGE_CEILING),
    });
    let event = wire_at(&intersect, &["event_operator"]);
    assert_wire_text(event, &["op"], "intersect");
    assert_wire_bytes(event, &["cursor"], &EVENT_CURSOR_BYTES);
    let operands = wire_at(event, &["operands"]).as_array().unwrap();
    for (length, valid) in [(0, false), (1, false), (8, true), (9, false)] {
        let mut map = intersect.clone();
        set_wire_field(
            &mut map,
            &["event_operator", "operands"],
            Cbor::Array(vec![operands[0].clone(); length]),
        );
        let result =
            validate_event_operator(&decode_event_request(&wire_bytes(&map)), EVENT_PAGE_CEILING);
        if valid {
            result.unwrap();
        } else {
            assert!(
                matches!(result, Err(brain_core::Error::InvalidArgument(_))),
                "{length} operands"
            );
        }
    }
    let mut mixed_operands = operands.clone();
    set_wire_field(
        &mut mixed_operands[1],
        &["projection"],
        wire_at(&list, &["event_operator", "projection"]).clone(),
    );
    assert_bad_event_request(&intersect, &["operands"], Cbor::Array(mixed_operands));

    let mut truncated = wire_bytes(&intersect);
    let cursor_offset = truncated
        .windows(EVENT_CURSOR_BYTES.len())
        .position(|bytes| bytes == EVENT_CURSOR_BYTES)
        .unwrap();
    truncated.truncate(cursor_offset + EVENT_CURSOR_BYTES.len() - 1);
    assert_malformed(
        "truncated cursor byte string",
        RequestBody::decode(Opcode::RecallReq, &truncated),
    );

    let window = encode_operator(EventOperatorWire::TimeWindow {
        operand,
        projection: EventProjectionWire::Value { schema_type: None },
        interval: EventInterval::new(EVENT_AT, EVENT_AT + 1).unwrap(),
        cursor: None,
        page_size: Some(1),
    });
    let event = wire_at(&window, &["event_operator"]);
    assert_wire_text(event, &["op"], "time_window");
    assert!(wire_field(wire_at(event, &["projection"]), "schema_type").is_none());
    for end in [EVENT_AT, EVENT_AT - 1] {
        assert_bad_event_request(
            &window,
            &["interval", "end_unix_nanos"],
            Cbor::Integer(end.into()),
        );
    }
    for (path, value) in [
        (&["op"][..], Cbor::Text("unknown".into())),
        (&["op"][..], Cbor::Integer(0u32.into())),
        (&["cursor"][..], Cbor::Bool(true)),
        (&["projection", "kind"][..], Cbor::Text("unknown".into())),
        (
            &["operand", "entity_ids"][..],
            Cbor::Array(vec![Cbor::Bytes(vec![0; 15])]),
        ),
        (
            &["operand", "entity_ids"][..],
            Cbor::Array(vec![Cbor::Array(vec![Cbor::Integer(0u32.into()); 16])]),
        ),
    ] {
        assert_bad_event_request(&window, path, value);
    }
    assert_bad_event_request(
        &list,
        &["projection", "schema_type"],
        Cbor::Integer(1u32.into()),
    );
    for (key, mut filters) in [
        (
            "entity_ids",
            (0u128..33)
                .map(|id| Cbor::Bytes(id.to_be_bytes().to_vec()))
                .collect::<Vec<_>>(),
        ),
        (
            "predicate_ids",
            (0u32..33).map(|id| Cbor::Integer(id.into())).collect(),
        ),
    ] {
        assert_bad_event_request(&list, &["operand", key], Cbor::Array(filters.clone()));
        filters.pop();
        let mut map = list.clone();
        set_wire_field(
            &mut map,
            &["event_operator", "operand", key],
            Cbor::Array(filters),
        );
        validate_event_operator(&decode_event_request(&wire_bytes(&map)), EVENT_PAGE_CEILING)
            .unwrap();
    }

    for (case, key, value) in [
        ("zero page size", "page_size", Cbor::Integer(0u32.into())),
        (
            "over-limit page size",
            "page_size",
            Cbor::Integer((EVENT_PAGE_CEILING + 1).into()),
        ),
    ] {
        let mut map = window.clone();
        set_wire_field(&mut map, &["event_operator", key], value);
        assert_invalid_event_request(case, decode_event_request(&wire_bytes(&map)));
    }
    let request = decode_event_request(&wire_bytes(&window));
    for (case, want, resolved_cell) in [
        ("want with event mode", Some(WantWire::Singular), None),
        (
            "cell with event mode",
            None,
            Some(ResolvedCell {
                subject: EID,
                predicate: "workspace:relates_to".into(),
            }),
        ),
    ] {
        let mixed = RecallRequest {
            want,
            resolved_cell,
            ..request.clone()
        };
        assert_invalid_event_request(
            case,
            decode_event_request(&RequestBody::Recall(mixed).encode()),
        );
    }
    intersect
}

#[cfg(test)]
fn decode_event_request(bytes: &[u8]) -> RecallRequest {
    let RequestBody::Recall(request) = RequestBody::decode(Opcode::RecallReq, bytes).unwrap()
    else {
        panic!("expected explicit event request");
    };
    request
}

#[cfg(test)]
fn assert_invalid_event_request(case: &str, request: RecallRequest) {
    let result = validate_event_operator(&request, EVENT_PAGE_CEILING);
    assert!(
        matches!(result, Err(brain_core::Error::InvalidArgument(_))),
        "{case}: {result:?}"
    );
}

#[cfg(test)]
fn assert_bad_event_request(request: &Cbor, path: &[&str], value: Cbor) {
    let mut request = request.clone();
    let path = [&["event_operator"][..], path].concat();
    set_wire_field(&mut request, &path, value);
    assert_malformed(
        &path.join("."),
        RequestBody::decode(Opcode::RecallReq, &wire_bytes(&request)),
    );
}

#[cfg(test)]
fn multihop_event_result_matrix() -> Cbor {
    let witness = EventWitnessWire {
        memory_id: mid(),
        span: TraceSpan::new(2, 9).unwrap(),
    };
    let witnesses = EventWitnessesWire::try_from(vec![witness]).unwrap();
    let page_value = |value| EventPageValueWire::new(value, witnesses.clone()).unwrap();
    let page = EventResultWire::CompletePage {
        values: vec![page_value(EventValueWire::EventId { event_id: FP })],
        next_cursor: Some(EVENT_CURSOR_BYTES.to_vec().into()),
    };
    let paged = event_response_wire(page, true);
    let result = wire_at(&paged, &["event_result"]);
    assert_wire_text(result, &["status"], "complete_page");
    assert_wire_bytes(result, &["next_cursor"], &EVENT_CURSOR_BYTES);
    let row = &wire_rows(result, &["values"])[0];
    assert_wire_text(row, &["value", "kind"], "event_id");
    assert_wire_bytes(row, &["value", "event_id"], &FP);
    let wire_witness = &wire_rows(row, &["witnesses"])[0];
    assert_eq!(
        wire_at(wire_witness, &["memory_id"]),
        &Cbor::serialized(&witness.memory_id).unwrap(),
        "a witness carries the packed memory id"
    );
    let mut bad_span = wire_witness.clone();
    set_wire_field(&mut bad_span, &["span", "end"], Cbor::Integer(2u32.into()));
    for (case, bad_witnesses) in [
        ("missing page evidence", vec![]),
        ("too many page witnesses", vec![wire_witness.clone(); 9]),
        (
            "witness ID as a byte string",
            vec![with_wire_field(
                wire_witness.clone(),
                "memory_id",
                Cbor::Bytes(vec![0; 16]),
            )],
        ),
        ("empty citation", vec![bad_span]),
    ] {
        let row = with_wire_field(row.clone(), "witnesses", Cbor::Array(bad_witnesses));
        assert_bad_event_result(
            &paged,
            case,
            with_wire_field(result.clone(), "values", Cbor::Array(vec![row])),
        );
    }
    let mut bad_value = row.clone();
    set_wire_field(
        &mut bad_value,
        &["value", "kind"],
        Cbor::Text("unknown".into()),
    );
    assert_bad_event_result(
        &paged,
        "unknown projected value",
        with_wire_field(result.clone(), "values", Cbor::Array(vec![bad_value])),
    );

    let map = event_response_wire(
        EventResultWire::CompletePage {
            values: vec![
                page_value(EventValueWire::Entity {
                    entity_id: EntityId::from_bytes(SID).into(),
                }),
                page_value(EventValueWire::Scalar {
                    value: StatementValueWire::UnixNanos(EVENT_AT),
                }),
                page_value(EventValueWire::Scalar {
                    value: StatementValueWire::Integer(-9),
                }),
            ],
            next_cursor: None,
        },
        true,
    );
    let result = wire_at(&map, &["event_result"]);
    let rows = wire_rows(result, &["values"]);
    assert_wire_text(&rows[0], &["value", "kind"], "entity");
    assert_wire_bytes(&rows[0], &["value", "entity_id"], &SID);
    for row in &rows[1..] {
        assert_wire_text(row, &["value", "kind"], "scalar");
    }
    assert!(wire_field(result, "next_cursor").is_none());
    let empty = event_response_wire(
        EventResultWire::CompletePage {
            values: vec![],
            next_cursor: None,
        },
        true,
    );
    assert!(wire_rows(&empty, &["event_result", "values"]).is_empty());

    for (total, witnesses, more_witnesses) in [
        (0, EventWitnessesWire::default(), false),
        (
            u64::MAX,
            EventWitnessesWire::try_from(
                (0..8u8)
                    .map(|index| EventWitnessWire {
                        memory_id: u128::from(index),
                        span: witness.span,
                    })
                    .collect::<Vec<_>>(),
            )
            .unwrap(),
            true,
        ),
    ] {
        let map = event_response_wire(
            EventResultWire::CompleteCount {
                total,
                witnesses,
                more_witnesses,
            },
            !more_witnesses,
        );
        let result = wire_at(&map, &["event_result"]);
        assert_wire_text(result, &["status"], "complete_count");
        assert_eq!(wire_at(result, &["total"]), &Cbor::Integer(total.into()));
        assert_eq!(
            wire_rows(result, &["witnesses"]).len(),
            if total == 0 { 0 } else { 8 }
        );
        assert_eq!(
            wire_at(result, &["more_witnesses"]),
            &Cbor::Bool(more_witnesses)
        );
        assert!(wire_field(result, "next_cursor").is_none());
        assert_bad_event_result(
            &map,
            "count with next cursor",
            with_wire_field(
                result.clone(),
                "next_cursor",
                Cbor::Bytes(EVENT_CURSOR_BYTES.to_vec()),
            ),
        );
    }
    for (reason, tag) in [
        (
            EventIncompleteReasonWire::WorkBudgetExhausted,
            "work_budget_exhausted",
        ),
        (
            EventIncompleteReasonWire::DeadlineExceeded,
            "deadline_exceeded",
        ),
        (
            EventIncompleteReasonWire::PageBudgetExhausted,
            "page_budget_exhausted",
        ),
    ] {
        let map = event_response_wire(EventResultWire::Incomplete { reason }, false);
        let result = wire_at(&map, &["event_result"]);
        assert_wire_text(result, &["status"], "incomplete");
        assert_wire_text(result, &["reason"], tag);
        assert_eq!(result.as_map().unwrap().len(), 2);
        for (key, value) in [
            ("total", Cbor::Integer(0u32.into())),
            ("next_cursor", Cbor::Bytes(EVENT_CURSOR_BYTES.to_vec())),
            ("status", Cbor::Text("unknown".into())),
            ("reason", Cbor::Text("unknown".into())),
        ] {
            assert_bad_event_result(&map, key, with_wire_field(result.clone(), key, value));
        }
    }
    paged
}

#[cfg(test)]
fn event_response_wire(result: EventResultWire, evidence_complete: bool) -> Cbor {
    let frame = RecallResponseFrame::for_event(result.clone(), None);
    assert_eq!(frame.event_result, Some(result));
    assert!(frame.is_final);
    assert_eq!(frame.shape, AnswerShapeWire::Passages);
    assert_eq!(frame.shape_disposition, ShapeDispositionWire::NotDeclared);
    assert_eq!(frame.evidence_complete, evidence_complete);
    assert_eq!(frame.cumulative_count, 0);
    assert!(frame.memories.is_empty());
    assert!(frame.claims.is_empty());
    assert!(frame.claims_next_cursor.is_empty());
    assert!(frame.cell.is_none());
    response_wire(ResponseBody::Recall(frame))
}

#[cfg(test)]
fn assert_bad_event_result(response: &Cbor, case: &str, result: Cbor) {
    let bytes = wire_bytes(&with_wire_field(response.clone(), "event_result", result));
    assert_malformed(case, ResponseBody::decode(Opcode::RecallResp, &bytes));
}

fn manifest_json(cases: &[Case]) -> String {
    let manifest: Vec<_> = cases
        .iter()
        .map(|case| ManifestEntry {
            name: case.name.to_string(),
            opcode: format!("0x{:04X}", case.opcode.as_u16()),
            kind: case.kind.as_str().to_string(),
            payload_len: case.bytes.len(),
        })
        .collect();
    serde_json::to_string_pretty(&manifest).expect("serialize manifest") + "\n"
}

fn corpus_failures(cases: &[Case]) -> Vec<String> {
    let mut failures = Vec::new();
    let mut covered = std::collections::BTreeSet::new();
    for case in cases {
        covered.insert(case.opcode.as_u16());
        if (case.reencode)() != case.bytes {
            failures.push(format!("{}: nondeterministic encoding", case.name));
        }
    }
    for (family, op) in required_families() {
        if !covered.contains(&op.as_u16()) {
            failures.push(format!(
                "coverage gap: family '{family}' (0x{:04X}) has no corpus case",
                op.as_u16()
            ));
        }
    }
    failures
}

#[cfg(not(test))]
pub fn write_conformance_corpus(output: &Path) -> io::Result<usize> {
    let cases = corpus();
    let mut failures = corpus_failures(&cases);
    for case in &cases {
        if let Err(reason) = (case.roundtrip)(&case.bytes) {
            failures.push(format!("{}: {reason}", case.name));
        }
    }
    if !failures.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            failures.join("\n"),
        ));
    }

    for case in &cases {
        write_candidate(&output.join(format!("{}.bin", case.name)), &case.bytes)?;
        write_candidate(
            &output.join(format!("{}.json", case.name)),
            format!("{}\n", case.json).as_bytes(),
        )?;
    }
    write_candidate(&output.join("index.json"), manifest_json(&cases).as_bytes())?;
    Ok(cases.len())
}

#[cfg(not(test))]
fn write_candidate(path: &Path, contents: &[u8]) -> io::Result<()> {
    let staging = path.with_extension(format!("candidate-{}", uuid::Uuid::new_v4()));
    let write = || {
        let mut file = fs::File::create_new(&staging)?;
        file.write_all(contents)?;
        drop(file);
        fs::rename(staging, path)
    };
    write().map_err(|error| io::Error::new(error.kind(), format!("{}: {error}", path.display())))
}

#[test]
fn wire_encoding_matches_golden_corpus_bytes() {
    let dir = corpus_dir();
    let cases = corpus();
    let mut failures = corpus_failures(&cases);

    for case in &cases {
        let bin_path = dir.join(format!("{}.bin", case.name));
        let json_path = dir.join(format!("{}.json", case.name));

        match fs::read(&bin_path) {
            Ok(golden) => {
                if golden != case.bytes {
                    failures.push(format!(
                        "{}: encoded bytes ({}) != golden ({})",
                        case.name,
                        case.bytes.len(),
                        golden.len()
                    ));
                }
                if let Err(reason) = (case.roundtrip)(&golden) {
                    failures.push(format!("{}: {reason}", case.name));
                }
            }
            Err(error) => failures.push(format!("{}: {error}", bin_path.display())),
        }
        match fs::read_to_string(&json_path) {
            Ok(golden) if golden == format!("{}\n", case.json) => {}
            Ok(_) => failures.push(format!("{}: JSON mirror differs from golden", case.name)),
            Err(error) => failures.push(format!("{}: {error}", json_path.display())),
        }
    }

    let index_path = dir.join("index.json");
    match fs::read_to_string(&index_path) {
        Ok(golden) if golden == manifest_json(&cases) => {}
        Ok(_) => failures.push("index.json differs from golden".to_string()),
        Err(error) => failures.push(format!("{}: {error}", index_path.display())),
    }

    assert!(
        failures.is_empty(),
        "conformance corpus failures:\n{}",
        failures.join("\n")
    );
}

/// A statement read names its polarity, so a value the memory denies or
/// replaces is never read back as one its subject holds.
#[test]
fn a_statement_read_carries_its_polarity_as_text_and_round_trips_a_denial() {
    for (polarity, text, stored) in [
        (
            brain_core::nodes::Polarity::Positive,
            "positive",
            brain_core::Polarity::Affirmed,
        ),
        (
            brain_core::nodes::Polarity::Negative,
            "negative",
            brain_core::Polarity::Denied,
        ),
    ] {
        let view = StatementView {
            polarity,
            ..sample_statement_view()
        };
        let mut bytes = Vec::new();
        ciborium::into_writer(&view, &mut bytes).unwrap();
        assert_wire_text(&wire_map(&bytes), &["polarity"], text);
        let decoded: StatementView = ciborium::from_reader(bytes.as_slice()).unwrap();
        assert_eq!(decoded, view);
        let statement = decoded
            .to_statement(brain_core::PredicateId::from(1))
            .unwrap();
        assert_eq!(statement.polarity, stored);
        let back = StatementView::from_statement(&statement, view.predicate.clone());
        assert_eq!(back.polarity, polarity);
    }
}
