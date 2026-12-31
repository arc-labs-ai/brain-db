//! Hostile and boundary input on the CBOR/TCP data plane.
//!
//! What this file proves, for the frame codec (`Frame::decode`), the request
//! envelope (`RequestEnvelope::decode_prefix`) and the body decoders
//! (`RequestBody::decode`, `ResponseBody::decode`):
//!
//! - every malformed input yields a typed [`ProtocolError`] — `Truncated`,
//!   `OversizePayload`, a header-validation variant, `UnknownOpcode` or
//!   `MalformedPayload` — and never a panic, a hang or a stack overflow;
//! - a length, count or nesting the client *declares* never turns into an
//!   allocation of that size: a counting global allocator records the largest
//!   single allocation made while each hostile input decodes;
//! - where the decoder is lenient (indefinite lengths, non-minimal integers,
//!   semantic tags, unknown envelope keys, non-finite request floats), the
//!   leniency is pinned so a change to it is a visible decision;
//! - request and response bodies round-trip at their numeric and textual
//!   boundaries, byte-for-byte deterministically.
//!
//! Tests marked `#[ignore = "bug: …"]` assert the behaviour the wire spec
//! (`spec/04_wire_protocol`) requires and the decoder does not yet provide.
//!
//! The golden corpus (`tests/conformance.rs`) already pins one sample of every
//! opcode; `codec/frame.rs` unit tests pin the basic header refusals. This file
//! covers what those do not: limits, every prefix, every opcode against a
//! hostile corpus, and the CBOR edge cases.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::num::NonZeroU32;

use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::ops::capabilities::GetCapabilitiesRequest;
use brain_protocol::{
    ActAs, ByeRequest, CancelStreamAck, CancelStreamRequest, CancellationReason, Capped,
    ClientPongRequest, ClientRequestId, EdgeKindWire, EdgeRequest, EncodeRequest,
    EncodeVectorDirectRequest, EntityRefWire, ErrorCategoryWire, ErrorCode, ErrorCodeWire,
    ErrorDetails, ErrorResponse, ExtractionMode, ForgetMode, ForgetRequest, Frame, Header,
    LinkRequest, MemoryGetRequest, MemoryKindWire, MemorySimilarRequest, Opcode, PathAnchorWire,
    PathCompletionWire, PathStopWire, PathView, PingRequest, PongResponse, ProtocolError,
    RequestBody, RequestEnvelope, ResponseBody, ServerPingResponse, SessionCreateRequest,
    SessionCreateResponse, SessionDeleteRequest, SessionGetRequest, SpaceCreateRequest,
    SpaceDeleteRequest, SpaceStateRequest, SpaceStatusRequest, TraceContext, TxnAbortRequest,
    TxnBeginRequest, TxnCommitRequest, WaitMode, HEADER_SIZE, MAX_PAYLOAD_BYTES,
};
use ciborium::Value;

// ---------------------------------------------------------------------------
// Allocation probe: the largest single allocation on the current thread.
// ---------------------------------------------------------------------------

struct PeakAllocator;

thread_local! {
    static PEAK: Cell<Option<usize>> = const { Cell::new(None) };
}

fn note_allocation(size: usize) {
    let _ = PEAK.try_with(|peak| {
        if let Some(largest) = peak.get() {
            if size > largest {
                peak.set(Some(size));
            }
        }
    });
}

// SAFETY: every operation is forwarded to System with the original arguments;
// the probe only reads the requested size.
unsafe impl GlobalAlloc for PeakAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        note_allocation(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        note_allocation(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        note_allocation(new_size);
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: PeakAllocator = PeakAllocator;

/// Runs `work` and returns its result with the largest single allocation
/// (in bytes) it made on this thread.
fn peak_allocation<R>(work: impl FnOnce() -> R) -> (R, usize) {
    PEAK.with(|peak| peak.set(Some(0)));
    let result = work();
    let peak = PEAK
        .with(|peak| peak.replace(None))
        .expect("allocation probe armed");
    (result, peak)
}

/// serde's `size_hint::cautious` ceiling on any declared-length preallocation.
const SERDE_PREALLOC_CAP: usize = 1 << 20;

/// Generous ceiling for a decode that should allocate nothing sized by input.
const SMALL_ALLOCATION: usize = 64 * 1024;

// ---------------------------------------------------------------------------
// Raw CBOR building.
// ---------------------------------------------------------------------------

/// A raw CBOR byte builder, for items `ciborium::Value` cannot express
/// (indefinite lengths, non-minimal heads, lying lengths, invalid UTF-8).
#[derive(Default)]
struct Cbor(Vec<u8>);

impl Cbor {
    fn new() -> Self {
        Self::default()
    }

    /// A major-type head with the shortest argument encoding.
    fn head(mut self, major: u8, argument: u64) -> Self {
        let m = major << 5;
        match argument {
            0..=23 => self.0.push(m | argument as u8),
            24..=0xff => self.0.extend_from_slice(&[m | 24, argument as u8]),
            0x100..=0xffff => {
                self.0.push(m | 25);
                self.0.extend_from_slice(&(argument as u16).to_be_bytes());
            }
            0x1_0000..=0xffff_ffff => {
                self.0.push(m | 26);
                self.0.extend_from_slice(&(argument as u32).to_be_bytes());
            }
            _ => {
                self.0.push(m | 27);
                self.0.extend_from_slice(&argument.to_be_bytes());
            }
        }
        self
    }

    fn text(self, s: &str) -> Self {
        self.head(3, s.len() as u64).raw(s.as_bytes())
    }

    fn raw(mut self, bytes: &[u8]) -> Self {
        self.0.extend_from_slice(bytes);
        self
    }

    fn repeat(mut self, bytes: &[u8], times: usize) -> Self {
        for _ in 0..times {
            self.0.extend_from_slice(bytes);
        }
        self
    }

    fn done(self) -> Vec<u8> {
        self.0
    }
}

fn cbor(value: &Value) -> Vec<u8> {
    let mut out = Vec::new();
    ciborium::into_writer(value, &mut out).expect("encode CBOR value");
    out
}

fn to_value<T: serde::Serialize>(item: &T) -> Value {
    let mut out = Vec::new();
    ciborium::into_writer(item, &mut out).expect("encode item");
    ciborium::from_reader(out.as_slice()).expect("item as CBOR value")
}

fn entries_of(bytes: &[u8]) -> Vec<(Value, Value)> {
    match ciborium::from_reader::<Value, _>(bytes).expect("CBOR map") {
        Value::Map(entries) => entries,
        other => panic!("expected a CBOR map, got {other:?}"),
    }
}

fn set_entry(entries: &mut Vec<(Value, Value)>, key: &str, value: Value) {
    match entries.iter_mut().find(|(k, _)| k.as_text() == Some(key)) {
        Some(entry) => entry.1 = value,
        None => entries.push((Value::Text(key.into()), value)),
    }
}

/// `body`'s CBOR map with `key` replaced (or added) as `value`.
fn with_field(body: &RequestBody, key: &str, value: Value) -> Vec<u8> {
    let mut entries = entries_of(&body.encode());
    set_entry(&mut entries, key, value);
    cbor(&Value::Map(entries))
}

fn int(v: i64) -> Value {
    Value::Integer(v.into())
}

fn uint(v: u64) -> Value {
    Value::Integer(v.into())
}

fn tagged(tag: u64, inner: Value) -> Value {
    Value::Tag(tag, Box::new(inner))
}

fn is_malformed<T>(result: &Result<T, ProtocolError>) -> bool {
    matches!(result, Err(ProtocolError::MalformedPayload(_)))
}

#[track_caller]
fn assert_malformed<T: std::fmt::Debug>(result: Result<T, ProtocolError>, case: &str) {
    assert!(
        is_malformed(&result),
        "{case}: expected MalformedPayload, got {result:?}"
    );
}

// ---------------------------------------------------------------------------
// Sample bodies.
// ---------------------------------------------------------------------------

fn act_as() -> ActAs {
    ActAs {
        namespace: "acme".into(),
        space: "acme:u1".into(),
        subject: String::new(),
        grant: 1,
    }
}

fn encode_request(text: &str) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 7,
        txn_id: None,
        source_context: None,
        act_as: Some(act_as()),
        wait: WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn encode_body() -> RequestBody {
    RequestBody::Encode(encode_request("hello"))
}

fn ping_body(stamp: u64) -> RequestBody {
    RequestBody::Ping(PingRequest {
        client_timestamp_unix_nanos: stamp,
    })
}

fn forget_body(memory_id: u128) -> RequestBody {
    RequestBody::Forget(ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    })
}

fn link_body(weight: f32) -> RequestBody {
    RequestBody::Link(LinkRequest {
        source: 1,
        target: 2,
        kind: EdgeKindWire::Caused,
        weight,
        txn_id: None,
        act_as: None,
    })
}

fn txn_begin_body() -> RequestBody {
    RequestBody::TxnBegin(TxnBeginRequest {
        txn_id: [1; 16],
        timeout_seconds: 30,
        act_as: None,
    })
}

/// Representative request bodies for decoder checks.
fn strict_bodies() -> Vec<RequestBody> {
    vec![
        ping_body(1),
        RequestBody::ClientPong(ClientPongRequest {
            server_timestamp_unix_nanos: 1,
            client_timestamp_unix_nanos: 2,
        }),
        RequestBody::Bye(ByeRequest {
            reason: Some("done".into()),
        }),
        RequestBody::CancelStream(CancelStreamRequest {
            target_stream_id: 3,
            reason: CancellationReason::Timeout,
        }),
        encode_body(),
        forget_body(1),
        link_body(0.5),
        RequestBody::MemoryGet(MemoryGetRequest {
            memory_id: 1,
            act_as: None,
        }),
        RequestBody::SessionGet(SessionGetRequest {
            session_id: 9,
            act_as: None,
        }),
        RequestBody::MemorySimilar(MemorySimilarRequest {
            memory_id: 1,
            limit: Some(5),
            min_score: Some(0.5),
            same_speaker: false,
            act_as: None,
        }),
    ]
}

fn sample_envelope() -> RequestEnvelope {
    RequestEnvelope {
        idempotency_key: Some([0x5a; 16]),
        timeout_ms: NonZeroU32::new(1_500),
        ..RequestEnvelope::default()
    }
}

fn request_payload(envelope: &RequestEnvelope, body: &RequestBody) -> Vec<u8> {
    let mut payload = Vec::new();
    envelope
        .encode_into(&mut payload)
        .expect("sample envelope encodes");
    body.encode_into(&mut payload);
    payload
}

fn request_wire(envelope: &RequestEnvelope, body: &RequestBody, flags: u8, stream: u32) -> Vec<u8> {
    Frame::new(
        body.opcode().as_u16(),
        flags,
        stream,
        request_payload(envelope, body),
    )
    .encode()
}

/// Frame → opcode → envelope → body, the way the server reads a request.
fn decode_request_frame(
    wire: &[u8],
) -> Result<(Header, RequestEnvelope, RequestBody), ProtocolError> {
    let (frame, tail) = Frame::decode(wire)?;
    assert!(tail.is_empty(), "one frame on the wire");
    let opcode = Opcode::from_u16(frame.header.opcode_u16())?;
    let (envelope, body) = RequestEnvelope::decode_prefix(&frame.payload)?;
    Ok((frame.header, envelope, RequestBody::decode(opcode, body)?))
}

fn sealed_header(opcode: u16, payload_len: u32, payload_crc: [u8; 4]) -> [u8; HEADER_SIZE] {
    let mut header = Header::new(opcode, 0, 1, payload_len);
    header.payload_crc32c = payload_crc;
    header.seal();
    bytemuck::cast(header)
}

/// Every known opcode.
fn known_opcodes() -> Vec<Opcode> {
    (0..=u16::MAX)
        .filter_map(|v| Opcode::from_u16(v).ok())
        .collect()
}

/// Nested one-element arrays `depth` deep around an integer.
fn nested_arrays(depth: usize) -> Vec<u8> {
    Cbor::new().repeat(&[0x81], depth).raw(&[0x00]).done()
}

/// A map with one unknown key `zz` holding `value`.
fn unknown_key_holding(value: &[u8]) -> Vec<u8> {
    Cbor::new().raw(&[0xa1]).text("zz").raw(value).done()
}

// ---------------------------------------------------------------------------
// Frame header limits.
// ---------------------------------------------------------------------------

mod frame_header {
    use super::*;

    #[test]
    fn a_zero_length_frame_carries_no_body_and_an_empty_body_is_malformed() {
        let wire = Frame::new(Opcode::Ping.as_u16(), 0, 0, Vec::new()).encode();
        assert_eq!(wire.len(), HEADER_SIZE);
        let (frame, tail) = Frame::decode(&wire).expect("empty frame decodes");
        assert!(tail.is_empty() && frame.payload.is_empty());
        assert_malformed(
            RequestBody::decode(Opcode::Ping, &frame.payload),
            "empty PING body",
        );
    }

    #[test]
    fn a_zero_length_payload_must_carry_a_zero_payload_crc() {
        let wire = sealed_header(Opcode::Ping.as_u16(), 0, [0, 0, 0, 1]);
        assert_eq!(Frame::decode(&wire), Err(ProtocolError::BadPayloadCrc));
    }

    #[test]
    fn a_header_claiming_the_full_length_with_no_payload_is_truncated_without_allocating_it() {
        let max = MAX_PAYLOAD_BYTES as u32;
        let wire = sealed_header(Opcode::EncodeReq.as_u16(), max, [0; 4]);
        let header = Header::decode(&wire).expect("the 24-bit maximum is a valid header");
        assert_eq!(header.payload_len_u32(), max);

        let (result, peak) = peak_allocation(|| Frame::decode(&wire).map(|_| ()));
        assert_eq!(
            result,
            Err(ProtocolError::Truncated {
                have: HEADER_SIZE,
                need: HEADER_SIZE + MAX_PAYLOAD_BYTES,
            })
        );
        assert!(peak < SMALL_ALLOCATION, "allocated {peak} bytes");
    }

    #[test]
    fn the_negotiated_maximum_admits_its_own_length_and_refuses_one_more() {
        let wire = Frame::new(Opcode::EncodeReq.as_u16(), 0, 1, vec![0xab; 64]).encode();
        let (frame, _) = Frame::decode_with_max(&wire, 64).expect("length == max");
        assert_eq!(frame.payload.len(), 64);
        assert_eq!(
            Frame::decode_with_max(&wire, 63).map(|_| ()),
            Err(ProtocolError::OversizePayload { len: 64, max: 63 })
        );

        let empty = Frame::new(Opcode::Ping.as_u16(), 0, 0, Vec::new()).encode();
        assert!(
            Frame::decode_with_max(&empty, 0).is_ok(),
            "zero max, zero length"
        );
        assert_eq!(
            Frame::decode_with_max(&wire, 0).map(|_| ()),
            Err(ProtocolError::OversizePayload { len: 64, max: 0 })
        );
    }

    #[test]
    fn an_oversize_claim_is_refused_before_the_missing_bytes_are_noticed() {
        let wire = Frame::new(Opcode::EncodeReq.as_u16(), 0, 1, vec![0xab; 64]).encode();
        let header_only = &wire[..HEADER_SIZE];
        assert_eq!(
            Frame::decode_with_max(header_only, 63).map(|_| ()),
            Err(ProtocolError::OversizePayload { len: 64, max: 63 })
        );
        assert_eq!(
            Frame::decode_with_max(header_only, 64).map(|_| ()),
            Err(ProtocolError::Truncated {
                have: HEADER_SIZE,
                need: HEADER_SIZE + 64,
            })
        );
    }

    #[test]
    fn header_checks_run_magic_then_reserved_then_flags_then_crc() {
        let valid = Frame::new(Opcode::EncodeReq.as_u16(), 0, 1, b"xy".to_vec()).encode();
        type Mutation = fn(&mut Vec<u8>);
        let cases: [(&str, Mutation, ProtocolError); 7] = [
            (
                "bad magic and a reserved byte",
                |b| {
                    b[0] = b'X';
                    b[18] = 1;
                },
                ProtocolError::BadMagic,
            ),
            (
                "reserved_a with a stale crc",
                |b| b[18] = 1,
                ProtocolError::ReservedFieldNonZero,
            ),
            (
                "reserved_b with a stale crc",
                |b| b[30] = 1,
                ProtocolError::ReservedFieldNonZero,
            ),
            (
                "reserved flag bit with a stale crc",
                |b| b[6] |= 0x01,
                ProtocolError::ReservedFieldNonZero,
            ),
            ("header crc", |b| b[7] ^= 0xff, ProtocolError::BadHeaderCrc),
            (
                "length changed without resealing",
                |b| b[17] ^= 0x01,
                ProtocolError::BadHeaderCrc,
            ),
            (
                "payload byte",
                |b| b[HEADER_SIZE] ^= 0xff,
                ProtocolError::BadPayloadCrc,
            ),
        ];
        for (case, mutate, expected) in cases {
            let mut wire = valid.clone();
            mutate(&mut wire);
            assert_eq!(Frame::decode(&wire).map(|_| ()), Err(expected), "{case}");
        }
    }

    #[test]
    fn back_to_back_frames_decode_in_order_and_leave_no_tail() {
        let first = request_wire(&sample_envelope(), &ping_body(1), 0, 0);
        let second = request_wire(&RequestEnvelope::default(), &encode_body(), 0x80, u32::MAX);
        let stream = [first.as_slice(), second.as_slice()].concat();

        let (one, rest) = Frame::decode(&stream).expect("first frame");
        assert_eq!(one.header.opcode_u16(), Opcode::Ping.as_u16());
        assert_eq!(rest.len(), second.len());
        let (two, rest) = Frame::decode(rest).expect("second frame");
        assert_eq!(two.header.stream_id_u32(), u32::MAX);
        assert_eq!(two.header.flags_u8(), 0x80);
        assert!(rest.is_empty());
    }

    #[test]
    fn the_frame_layer_carries_an_unknown_opcode_for_the_dispatcher_to_refuse() {
        let wire = Frame::new(0xffff, 0, 1, vec![0xa0]).encode();
        let (frame, _) = Frame::decode(&wire).expect("frames are opcode-agnostic");
        let refused = Opcode::from_u16(frame.header.opcode_u16()).unwrap_err();
        assert_eq!(refused, ProtocolError::UnknownOpcode(0xffff));
        assert_eq!(refused.code(), ErrorCode::BadOpcode);
        assert_eq!(
            decode_request_frame(&wire).map(|_| ()),
            Err(ProtocolError::UnknownOpcode(0xffff))
        );
    }
}

// ---------------------------------------------------------------------------
// Truncation at every prefix.
// ---------------------------------------------------------------------------

mod truncation {
    use super::*;

    #[test]
    fn every_prefix_of_a_request_frame_is_truncated_naming_the_bytes_needed() {
        let wire = request_wire(&sample_envelope(), &encode_body(), 0, 1);
        for n in 0..wire.len() {
            let need = if n < HEADER_SIZE {
                HEADER_SIZE
            } else {
                wire.len()
            };
            assert_eq!(
                Frame::decode(&wire[..n]).map(|_| ()),
                Err(ProtocolError::Truncated { have: n, need }),
                "prefix of {n} bytes"
            );
        }
        assert!(
            decode_request_frame(&wire).is_ok(),
            "the whole frame decodes"
        );
    }

    #[test]
    fn every_prefix_of_a_request_payload_in_a_sealed_frame_is_malformed() {
        let body = encode_body();
        let payload = request_payload(&sample_envelope(), &body);
        for n in 0..payload.len() {
            let wire = Frame::new(body.opcode().as_u16(), 0, 1, payload[..n].to_vec()).encode();
            assert_malformed(decode_request_frame(&wire), &format!("payload prefix {n}"));
        }
    }

    #[test]
    fn every_prefix_of_an_error_response_body_is_malformed() {
        let body = ResponseBody::Error(ErrorResponse {
            code: ErrorCodeWire::InvalidArgument,
            category: ErrorCategoryWire::Validation,
            message: "é".repeat(40),
            details: Some(ErrorDetails {
                field: Some("text".into()),
                expected: Some(String::new()),
                actual: None,
                lifecycle_reason: Some(MemoryLifecycleReason::Forgotten),
            }),
            retry_after_ms: Some(u32::MAX),
        });
        let bytes = body.encode();
        assert_eq!(ResponseBody::decode(Opcode::Error, &bytes), Ok(body));
        for n in 0..bytes.len() {
            assert_malformed(
                ResponseBody::decode(Opcode::Error, &bytes[..n]),
                &format!("error body prefix {n}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Opcodes: unknown values, wrong direction, every opcode against hostile bytes.
// ---------------------------------------------------------------------------

mod opcodes {
    use super::*;

    #[test]
    fn every_unassigned_opcode_value_is_refused_naming_the_value() {
        let mut known = 0usize;
        for v in 0..=u16::MAX {
            match Opcode::from_u16(v) {
                Ok(op) => {
                    known += 1;
                    assert_eq!(op.as_u16(), v);
                }
                Err(e) => assert_eq!(e, ProtocolError::UnknownOpcode(v)),
            }
        }
        assert!(known > 0);
        // The 0x02xx..=0xFFxx namespaces are reserved.
        for reserved in [0x0200, 0x7f00, 0xff00, 0xffff] {
            assert_eq!(
                Opcode::from_u16(reserved),
                Err(ProtocolError::UnknownOpcode(reserved))
            );
        }
    }

    #[test]
    fn a_body_decoder_refuses_an_opcode_of_the_wrong_direction() {
        for op in known_opcodes() {
            let as_request = RequestBody::decode(op, &[0xa0]);
            let as_response = ResponseBody::decode(op, &[0xa0]);
            let wrong = Err(ProtocolError::UnknownOpcode(op.as_u16()));
            if op.is_request() {
                assert!(
                    !matches!(as_request, Err(ProtocolError::UnknownOpcode(_))),
                    "{op:?} has a request decoder"
                );
                assert_eq!(as_response.map(|_| ()), wrong, "{op:?} as a response");
            } else {
                assert!(
                    !matches!(as_response, Err(ProtocolError::UnknownOpcode(_))),
                    "{op:?} has a response decoder"
                );
                assert_eq!(as_request.map(|_| ()), wrong, "{op:?} as a request");
            }
        }
    }

    /// Byte strings that are not a complete, valid body for any opcode.
    fn hostile_payloads() -> Vec<(&'static str, Vec<u8>)> {
        let huge = [0xff; 8];
        vec![
            ("empty", Vec::new()),
            ("lone break", vec![0xff]),
            ("reserved additional info 28", vec![0x1c]),
            ("reserved additional info 31 on a uint", vec![0x1f]),
            ("unterminated indefinite map", vec![0xbf]),
            ("unterminated indefinite array", vec![0x9f]),
            (
                "key declaring u64::MAX text bytes",
                Cbor::new().raw(&[0xa1, 0x7b]).raw(&huge).raw(b"x").done(),
            ),
            (
                "map declaring u64::MAX entries",
                Cbor::new().raw(&[0xbb]).raw(&huge).done(),
            ),
            (
                "array declaring u64::MAX items",
                Cbor::new().raw(&[0x9b]).raw(&huge).done(),
            ),
            (
                "100k-deep arrays under an unknown key",
                unknown_key_holding(&nested_arrays(100_000)),
            ),
            ("invalid UTF-8 key", vec![0xa1, 0x62, 0xc3, 0x28, 0x00]),
            (
                "unterminated indefinite text value",
                Cbor::new()
                    .raw(&[0xa1])
                    .text("zz")
                    .raw(&[0x7f, 0x61, b'a'])
                    .done(),
            ),
            ("trailing byte after an empty map", vec![0xa0, 0x00]),
        ]
    }

    #[test]
    fn every_opcode_refuses_every_hostile_payload_with_a_typed_error_and_bounded_memory() {
        let payloads = hostile_payloads();
        for op in known_opcodes() {
            for (case, payload) in &payloads {
                let (refusal, peak) = peak_allocation(|| {
                    if op.is_request() {
                        RequestBody::decode(op, payload).err()
                    } else {
                        ResponseBody::decode(op, payload).err()
                    }
                });
                assert!(
                    matches!(refusal, Some(ProtocolError::MalformedPayload(_))),
                    "{op:?} / {case}: expected MalformedPayload, got {refusal:?}"
                );
                assert!(
                    peak <= SERDE_PREALLOC_CAP,
                    "{op:?} / {case}: allocated {peak} bytes at once"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Map keys: unknown, duplicate, non-text.
// ---------------------------------------------------------------------------

mod map_keys {
    use super::*;

    #[test]
    fn a_strict_request_body_refuses_an_unknown_key_wherever_it_sits() {
        for body in strict_bodies() {
            let op = body.opcode();
            let bytes = body.encode();
            assert_eq!(RequestBody::decode(op, &bytes), Ok(body.clone()), "{op:?}");

            let mut last = entries_of(&bytes);
            last.push((Value::Text("zz_unknown".into()), uint(0)));
            assert_malformed(
                RequestBody::decode(op, &cbor(&Value::Map(last))),
                &format!("{op:?} unknown key last"),
            );

            let mut first = entries_of(&bytes);
            first.insert(0, (Value::Text("zz_unknown".into()), uint(0)));
            assert_malformed(
                RequestBody::decode(op, &cbor(&Value::Map(first))),
                &format!("{op:?} unknown key first"),
            );
        }
    }

    fn assert_unknown_key_refused(op: Opcode, bytes: &[u8], path: &[&str], case: &str) {
        let mut tail = bytes;
        let root: Value = ciborium::from_reader(&mut tail).expect("request body map");

        for first in [true, false] {
            let mut body = root.clone();
            let mut target = &mut body;
            for field in path {
                target = &mut target
                    .as_map_mut()
                    .expect("request field's parent map")
                    .iter_mut()
                    .find(|(key, _)| key.as_text() == Some(*field))
                    .unwrap_or_else(|| panic!("{case}: missing field {field}"))
                    .1;
            }

            let entries = target.as_map_mut().expect("request map to amend");
            let index = if first { 0 } else { entries.len() };
            entries.insert(index, (Value::Text("zz_unknown".into()), uint(0)));
            let mut amended = cbor(&body);
            amended.extend_from_slice(tail);
            assert_malformed(
                RequestBody::decode(op, &amended),
                &format!("{case} {path:?} unknown key at index {index}"),
            );
        }
    }

    #[test]
    fn every_request_body_refuses_an_unknown_key() {
        use std::collections::BTreeSet;
        use std::fs;
        use std::path::Path;

        use brain_protocol::envelope::carries_envelope;
        use brain_protocol::{FeedbackVerdictWire, MemoryFeedbackItem, MemoryFeedbackRequest};

        #[derive(serde::Deserialize)]
        struct CorpusCase {
            name: String,
            opcode: String,
            kind: String,
        }

        // The request corpus is built from the typed RequestBody variants.
        let corpus = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/conformance/corpus");
        let cases: Vec<CorpusCase> =
            serde_json::from_str(include_str!("conformance/corpus/index.json"))
                .expect("request corpus index");
        let mut covered = BTreeSet::new();
        for case in cases.into_iter().filter(|case| case.kind == "request") {
            let raw = u16::from_str_radix(case.opcode.trim_start_matches("0x"), 16)
                .expect("corpus opcode number");
            let op = Opcode::from_u16(raw).expect("corpus opcode");
            let payload = fs::read(corpus.join(format!("{}.bin", case.name)))
                .unwrap_or_else(|error| panic!("{}: {error}", case.name));
            let bytes = if carries_envelope(op) {
                RequestEnvelope::decode_prefix(&payload)
                    .expect("corpus request envelope")
                    .1
            } else {
                &payload
            };
            RequestBody::decode(op, bytes)
                .unwrap_or_else(|error| panic!("{}: valid request body: {error:?}", case.name));
            covered.insert(raw);
            assert_unknown_key_refused(op, bytes, &[], &case.name);
            let nested: &[&[&str]] = match op {
                Opcode::SubscribeReq => &[&["filter"], &["filter", "similar_to"], &["from_cursor"]],
                Opcode::ReceiptLookupReq => &[&["by"]],
                _ => &[],
            };
            for path in nested {
                assert_unknown_key_refused(op, bytes, path, &case.name);
            }
        }

        // MEMORY_FEEDBACK has no checked-in request corpus entry.
        let feedback = RequestBody::MemoryFeedback(
            MemoryFeedbackRequest::new(
                Some([7; 16]),
                vec![MemoryFeedbackItem {
                    memory_id: brain_core::MemoryId::pack(7, 42, 1).raw(),
                    verdict: FeedbackVerdictWire::Wrong,
                    statement_id: Some([8; 16]),
                }],
                None,
            )
            .expect("feedback bounds"),
        );
        let op = feedback.opcode();
        let bytes = feedback.encode();
        assert_eq!(RequestBody::decode(op, &bytes), Ok(feedback));
        assert_unknown_key_refused(op, &bytes, &[], "MEMORY_FEEDBACK");
        covered.insert(op.as_u16());

        let expected: BTreeSet<u16> = known_opcodes()
            .into_iter()
            .filter(|op| op.is_request())
            .map(Opcode::as_u16)
            .collect();
        assert_eq!(covered, expected, "request opcode coverage");

        // EXTRACT_BACKFILL is a typed admin payload without a TCP request opcode.
        use brain_protocol::ops::admin::{BackfillSelector, ExtractBackfillRequest};
        for selector in [
            BackfillSelector::Memory(42),
            BackfillSelector::Since {
                since_unix_nanos: 9,
            },
            BackfillSelector::All,
        ] {
            let request = ExtractBackfillRequest { selector };
            let bytes = cbor(&to_value(&request));
            assert_eq!(
                ciborium::from_reader::<ExtractBackfillRequest, _>(bytes.as_slice())
                    .expect("valid EXTRACT_BACKFILL payload"),
                request
            );
            let mut entries = entries_of(&bytes);
            entries.push((Value::Text("zz_unknown".into()), uint(0)));
            let amended = cbor(&Value::Map(entries));
            assert!(
                ciborium::from_reader::<ExtractBackfillRequest, _>(amended.as_slice()).is_err(),
                "EXTRACT_BACKFILL accepted an unknown key: {request:?}"
            );
        }
    }

    #[test]
    fn a_repeated_known_key_is_refused_in_ping_and_txn_begin() {
        let key = Value::Text("client_timestamp_unix_nanos".into());
        let ping = cbor(&Value::Map(vec![(key.clone(), uint(1)), (key, uint(2))]));
        assert_malformed(RequestBody::decode(Opcode::Ping, &ping), "PING");

        let mut entries = entries_of(&txn_begin_body().encode());
        entries.push((Value::Text("timeout_seconds".into()), uint(31)));
        assert_malformed(
            RequestBody::decode(Opcode::TxnBegin, &cbor(&Value::Map(entries))),
            "TXN_BEGIN",
        );
    }

    #[test]
    fn a_repeated_unknown_key_is_refused() {
        let key = Value::Text("zz".into());
        let bytes = cbor(&Value::Map(vec![(key.clone(), uint(1)), (key, uint(2))]));
        assert_malformed(
            RequestBody::decode(Opcode::SpaceStatusReq, &bytes),
            "repeated unknown SPACE_STATUS key",
        );
    }

    #[test]
    fn the_request_envelope_ignores_an_unknown_key() {
        let mut payload = cbor(&Value::Map(vec![(
            Value::Text("zz_unknown".into()),
            uint(1),
        )]));
        payload.push(0xa0);
        let (envelope, body) =
            RequestEnvelope::decode_prefix(&payload).expect("unknown envelope keys are ignored");
        assert_eq!(envelope, RequestEnvelope::default());
        assert_eq!(body, [0xa0]);
    }

    #[test]
    fn the_request_envelope_refuses_a_repeated_key() {
        let key = Value::Text("timeout_ms".into());
        let payload = cbor(&Value::Map(vec![(key.clone(), uint(5)), (key, uint(6))]));
        assert_malformed(
            RequestEnvelope::decode_prefix(&payload),
            "duplicate timeout_ms",
        );
    }

    #[test]
    fn a_map_key_given_as_a_byte_string_is_refused() {
        let bytes = cbor(&Value::Map(vec![(
            Value::Bytes(b"client_timestamp_unix_nanos".to_vec()),
            uint(5),
        )]));
        assert_malformed(RequestBody::decode(Opcode::Ping, &bytes), "byte-string key");
    }

    #[test]
    fn a_map_key_that_is_not_a_string_is_refused() {
        for (case, key) in [
            ("integer key", uint(0)),
            ("null key", Value::Null),
            ("array key", Value::Array(vec![])),
        ] {
            let bytes = cbor(&Value::Map(vec![(key, uint(5))]));
            assert_malformed(
                RequestBody::decode(Opcode::Ping, &bytes),
                &format!("PING {case}"),
            );
            assert_malformed(
                RequestBody::decode(Opcode::SpaceStatusReq, &bytes),
                &format!("SPACE_STATUS {case}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Wrong CBOR major types per field.
// ---------------------------------------------------------------------------

mod major_types {
    use super::*;

    #[test]
    fn an_encode_field_of_the_wrong_major_type_is_malformed() {
        let body = encode_body();
        let mut grant_negative = to_value(&act_as());
        let mut grant_wide = to_value(&act_as());
        let mut namespace_bytes = to_value(&act_as());
        if let (Value::Map(a), Value::Map(b), Value::Map(c)) =
            (&mut grant_negative, &mut grant_wide, &mut namespace_bytes)
        {
            set_entry(a, "grant", int(-1));
            set_entry(b, "grant", uint(u64::from(u32::MAX) + 1));
            set_entry(c, "namespace", Value::Bytes(b"acme".to_vec()));
        }
        let cases: Vec<(&str, &str, Value)> = vec![
            ("text as bytes", "text", Value::Bytes(b"hello".to_vec())),
            ("text as integer", "text", uint(5)),
            ("text as null", "text", Value::Null),
            (
                "text as array",
                "text",
                Value::Array(vec![Value::Text("h".into())]),
            ),
            ("session_id as text", "session_id", Value::Text("7".into())),
            ("session_id negative", "session_id", int(-1)),
            ("session_id as float", "session_id", Value::Float(7.0)),
            ("session_id as bool", "session_id", Value::Bool(true)),
            (
                "txn_id as text",
                "txn_id",
                Value::Text("0123456789abcdef".into()),
            ),
            ("txn_id 15 bytes", "txn_id", Value::Bytes(vec![1; 15])),
            ("txn_id 17 bytes", "txn_id", Value::Bytes(vec![1; 17])),
            ("txn_id as integer", "txn_id", uint(0)),
            ("wait as text", "wait", Value::Text("derived".into())),
            ("wait past the enum", "wait", uint(2)),
            ("wait past u8", "wait", uint(256)),
            ("allow_duplicates as integer", "allow_duplicates", uint(1)),
            ("act_as as array", "act_as", Value::Array(vec![])),
            ("act_as as text", "act_as", Value::Text("acme".into())),
            ("act_as.grant negative", "act_as", grant_negative),
            ("act_as.grant past u32", "act_as", grant_wide),
            ("act_as.namespace as bytes", "act_as", namespace_bytes),
        ];
        for (case, key, value) in cases {
            assert_malformed(
                RequestBody::decode(Opcode::EncodeReq, &with_field(&body, key, value)),
                case,
            );
        }
    }

    #[test]
    fn an_envelope_id_must_be_a_sixteen_byte_string() {
        let envelope_with = |value: Value| {
            let mut payload = cbor(&Value::Map(vec![(
                Value::Text("idempotency_key".into()),
                value,
            )]));
            payload.push(0xa0);
            RequestEnvelope::decode_prefix(&payload).map(|(envelope, _)| envelope)
        };
        assert_eq!(
            envelope_with(Value::Bytes(vec![7; 16])).map(|e| e.idempotency_key),
            Ok(Some([7; 16]))
        );
        for (case, value) in [
            ("array of 16 integers", Value::Array(vec![uint(7); 16])),
            ("15 bytes", Value::Bytes(vec![7; 15])),
            ("17 bytes", Value::Bytes(vec![7; 17])),
            ("16-character text", Value::Text("0123456789abcdef".into())),
            ("null (absent is omitted, never null)", Value::Null),
        ] {
            assert_malformed(envelope_with(value), case);
        }
    }

    #[test]
    fn a_body_id_given_as_an_array_of_integers_is_refused() {
        let array = Value::Array(vec![uint(1); 16]);
        assert_malformed(
            RequestBody::decode(
                Opcode::EncodeReq,
                &with_field(&encode_body(), "txn_id", array.clone()),
            ),
            "ENCODE txn_id",
        );
        assert_malformed(
            RequestBody::decode(
                Opcode::TxnBegin,
                &with_field(&txn_begin_body(), "txn_id", array),
            ),
            "TXN_BEGIN txn_id",
        );
    }

    #[test]
    fn a_memory_list_entity_given_as_an_array_of_integers_is_refused() {
        let opcode = Opcode::MemoryListReq;
        let fixture = include_bytes!("conformance/corpus/req_memory_list.bin");
        let (_, payload) =
            RequestEnvelope::decode_prefix(fixture).expect("corpus request envelope");
        let body = RequestBody::decode(opcode, payload).expect("MEMORY_LIST corpus body");
        let id: [u8; 16] = std::array::from_fn(|index| index as u8 + 1);

        let array = Value::Array(id.into_iter().map(|byte| uint(u64::from(byte))).collect());
        assert_malformed(
            RequestBody::decode(opcode, &with_field(&body, "entity", array)),
            "MEMORY_LIST entity as 16 integers",
        );

        let sent = with_field(&body, "entity", Value::Bytes(id.to_vec()));
        let decoded =
            RequestBody::decode(opcode, &sent).expect("MEMORY_LIST with a byte-string ID");
        let RequestBody::MemoryList(request) = &decoded else {
            panic!("expected MEMORY_LIST, got {decoded:?}");
        };
        assert_eq!(request.entity, Some(id));
        assert_eq!(decoded.encode(), sent);
    }

    #[test]
    fn a_request_id_in_txn_admin_procedural_and_subscribe_bodies_refuses_an_array_of_integers() {
        use brain_protocol::ops::admin::{AdminApproveMergeRequest, AdminRejectMergeRequest};
        use brain_protocol::ops::procedural::MaterializeProceduralRequest;
        use brain_protocol::ops::subscribe::{
            SubscribeRequest, SubscriptionCursor, SubscriptionFilter,
        };

        let id = [1; 16];
        let cases = [
            (
                Opcode::TxnCommit,
                "txn_id",
                RequestBody::TxnCommit(TxnCommitRequest {
                    txn_id: id,
                    act_as: None,
                }),
            ),
            (
                Opcode::TxnAbort,
                "txn_id",
                RequestBody::TxnAbort(TxnAbortRequest {
                    txn_id: id,
                    act_as: None,
                }),
            ),
            (
                Opcode::AdminApproveMergeReq,
                "proposal_id",
                RequestBody::AdminApproveMerge(AdminApproveMergeRequest { proposal_id: id }),
            ),
            (
                Opcode::AdminRejectMergeReq,
                "proposal_id",
                RequestBody::AdminRejectMerge(AdminRejectMergeRequest { proposal_id: id }),
            ),
            (
                Opcode::MaterializeProceduralReq,
                "space_id",
                RequestBody::MaterializeProcedural(MaterializeProceduralRequest {
                    space_id: id,
                    session_filter: None,
                    top_k: 20,
                    min_confidence: 0.0,
                    categories: vec![],
                    act_as: None,
                }),
            ),
            (
                Opcode::SubscribeReq,
                "from_cursor",
                RequestBody::Subscribe(SubscribeRequest {
                    filter: SubscriptionFilter {
                        session_filter: None,
                        kinds: None,
                        similar_to: None,
                        spaces: Some(vec![id]),
                        memory_ids: None,
                    },
                    include_history: false,
                    from_cursor: Some(SubscriptionCursor {
                        generation: id,
                        position: 1,
                    }),
                    max_inflight: 1,
                    act_as: None,
                }),
            ),
        ];

        for (opcode, field, body) in cases {
            let with_id = |value| {
                let value = if opcode == Opcode::SubscribeReq {
                    Value::Map(vec![
                        (Value::Text("generation".into()), value),
                        (Value::Text("position".into()), uint(1)),
                    ])
                } else {
                    value
                };
                with_field(&body, field, value)
            };
            assert_eq!(
                RequestBody::decode(opcode, &with_id(Value::Bytes(id.to_vec())))
                    .unwrap_or_else(|error| panic!("{opcode:?} {field}: {error:?}")),
                body,
            );
            for (case, value) in [
                ("16 integers", Value::Array(vec![uint(1); 16])),
                ("15 bytes", Value::Bytes(vec![1; 15])),
                ("17 bytes", Value::Bytes(vec![1; 17])),
            ] {
                assert_malformed(
                    RequestBody::decode(opcode, &with_id(value)),
                    &format!("{opcode:?} {field} with {case}"),
                );
            }
        }
    }

    #[test]
    fn every_entity_relation_statement_and_memory_request_id_refuses_an_array_of_integers() {
        let cases: &[(Opcode, &str, &[&str])] = &[
            (Opcode::EntityGetReq, "entity_get", &["entity_id"]),
            (Opcode::EntityMergeReq, "entity_merge", &["survivor"]),
            (Opcode::EntityMergeReq, "entity_merge", &["merged"]),
            (Opcode::EntityRenameReq, "entity_rename", &["entity_id"]),
            (
                Opcode::EntityTombstoneReq,
                "entity_tombstone",
                &["entity_id"],
            ),
            (
                Opcode::EntityUnmergeReq,
                "entity_unmerge",
                &["merged_entity"],
            ),
            (Opcode::EntityUpdateReq, "entity_update", &["entity_id"]),
            (
                Opcode::RelationCreateReq,
                "relation_create",
                &["from_entity"],
            ),
            (Opcode::RelationCreateReq, "relation_create", &["to_entity"]),
            (Opcode::RelationGetReq, "relation_get", &["relation_id"]),
            (
                Opcode::RelationListFromReq,
                "relation_list_from",
                &["from_entity"],
            ),
            (
                Opcode::RelationListToReq,
                "relation_list_to",
                &["to_entity"],
            ),
            (
                Opcode::RelationSupersedeReq,
                "relation_supersede",
                &["old_relation_id"],
            ),
            (
                Opcode::RelationTombstoneReq,
                "relation_tombstone",
                &["relation_id"],
            ),
            (
                Opcode::RelationTraverseReq,
                "relation_traverse",
                &["start_entity"],
            ),
            (Opcode::StatementCreateReq, "statement_create", &["subject"]),
            (
                Opcode::StatementCreateReq,
                "statement_create",
                &["object", "EntityRef"],
            ),
            (
                Opcode::StatementCreateReq,
                "statement_create",
                &["object", "MemoryRef"],
            ),
            (
                Opcode::StatementCreateReq,
                "statement_create",
                &["object", "StatementRef"],
            ),
            (Opcode::StatementGetReq, "statement_get", &["statement_id"]),
            (
                Opcode::StatementHistoryReq,
                "statement_history",
                &["anchor_id"],
            ),
            (Opcode::StatementListReq, "statement_list", &["subject"]),
            (
                Opcode::StatementResolveConflictReq,
                "statement_resolve_conflict",
                &["survivor_statement_id"],
            ),
            (
                Opcode::StatementRetierReq,
                "statement_retier",
                &["statement_id"],
            ),
            (
                Opcode::StatementRetractReq,
                "statement_retract",
                &["statement_id"],
            ),
            (
                Opcode::StatementSupersedeReq,
                "statement_supersede",
                &["old_statement_id"],
            ),
            (
                Opcode::StatementTombstoneReq,
                "statement_tombstone",
                &["statement_id"],
            ),
            (
                Opcode::StatementVoidReq,
                "statement_void",
                &["statement_id"],
            ),
            (Opcode::RecallReq, "recall", &["resolved_cell", "subject"]),
            (
                Opcode::EncodeVectorDirectReq,
                "encode_vector_direct",
                &["model_fingerprint"],
            ),
        ];
        let corpus =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/conformance/corpus");

        for &(opcode, fixture, path) in cases {
            let bytes = std::fs::read(corpus.join(format!("req_{fixture}.bin")))
                .unwrap_or_else(|error| panic!("{fixture}: {error}"));
            let payload = if brain_protocol::envelope::carries_envelope(opcode) {
                RequestEnvelope::decode_prefix(&bytes)
                    .expect("corpus request envelope")
                    .1
            } else {
                bytes.as_slice()
            };
            let body = RequestBody::decode(opcode, payload)
                .unwrap_or_else(|error| panic!("{opcode:?} corpus body: {error:?}"));

            let with_id = |id| {
                let mut encoded = match path {
                    [field] => with_field(&body, field, id),
                    [field, key] => {
                        let mut entries = entries_of(&body.encode());
                        let (_, parent) = entries
                            .iter_mut()
                            .find(|(name, _)| name.as_text() == Some(*field))
                            .expect("nested ID parent");
                        let nested = parent.as_map_mut().expect("nested ID map");
                        if *field == "object" {
                            nested.clear();
                        }
                        set_entry(nested, key, id);
                        cbor(&Value::Map(entries))
                    }
                    _ => panic!("unexpected ID path: {path:?}"),
                };
                if let RequestBody::EncodeVectorDirect(request) = &body {
                    encoded.extend(request.vector.iter().flat_map(|value| value.to_le_bytes()));
                }
                encoded
            };
            let sent = with_id(Value::Bytes((1..=16).collect::<Vec<u8>>()));
            let decoded = RequestBody::decode(opcode, &sent)
                .unwrap_or_else(|error| panic!("{opcode:?} {path:?} with 16 bytes: {error:?}"));
            assert_eq!(decoded.encode(), sent, "{opcode:?} {path:?}");
            for (case, value) in [
                ("16 integers", Value::Array(vec![uint(1); 16])),
                ("15 bytes", Value::Bytes(vec![1; 15])),
                ("17 bytes", Value::Bytes(vec![1; 17])),
            ] {
                assert_malformed(
                    RequestBody::decode(opcode, &with_id(value)),
                    &format!("{opcode:?} {path:?} with {case}"),
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Indefinite-length items.
// ---------------------------------------------------------------------------

mod indefinite {
    use super::*;

    /// An ENCODE body with `text` as the given raw item.
    fn encode_with_text_item(item: &[u8]) -> Vec<u8> {
        Cbor::new()
            .raw(&[0xa3])
            .text("text")
            .raw(item)
            .text("session_id")
            .raw(&[0x07])
            .text("txn_id")
            .raw(&[0xf6])
            .done()
    }

    fn bare_encode(text: &str) -> RequestBody {
        RequestBody::Encode(EncodeRequest {
            act_as: None,
            ..encode_request(text)
        })
    }

    #[test]
    fn an_indefinite_length_body_map_decodes_like_a_definite_one() {
        for body in [ping_body(5), encode_body()] {
            let definite = body.encode();
            assert!(
                (0xa0..=0xb7).contains(&definite[0]),
                "small definite map head"
            );
            let indefinite = Cbor::new()
                .raw(&[0xbf])
                .raw(&definite[1..])
                .raw(&[0xff])
                .done();
            assert_eq!(RequestBody::decode(body.opcode(), &indefinite), Ok(body));
        }
    }

    #[test]
    fn indefinite_text_and_byte_chunks_concatenate() {
        let chunks = Cbor::new()
            .raw(&[0x7f])
            .text("he")
            .text("llo")
            .raw(&[0xff])
            .done();
        assert_eq!(
            RequestBody::decode(Opcode::EncodeReq, &encode_with_text_item(&chunks)),
            Ok(bare_encode("hello"))
        );

        let id = Cbor::new()
            .raw(&[0x5f])
            .head(2, 8)
            .raw(&[0xaa; 8])
            .head(2, 8)
            .raw(&[0xbb; 8])
            .raw(&[0xff])
            .done();
        let bytes = Cbor::new()
            .raw(&[0xa3])
            .text("text")
            .text("hi")
            .text("session_id")
            .raw(&[0x07])
            .text("txn_id")
            .raw(&id)
            .done();
        let mut expected = [0xaa; 16];
        expected[8..].fill(0xbb);
        match RequestBody::decode(Opcode::EncodeReq, &bytes) {
            Ok(RequestBody::Encode(e)) => assert_eq!(e.txn_id, Some(expected)),
            other => panic!("chunked txn_id: {other:?}"),
        }
    }

    #[test]
    fn an_indefinite_text_chunk_of_another_major_type_is_malformed() {
        let chunks = Cbor::new()
            .raw(&[0x7f])
            .head(2, 2)
            .raw(b"he")
            .raw(&[0xff])
            .done();
        assert_malformed(
            RequestBody::decode(Opcode::EncodeReq, &encode_with_text_item(&chunks)),
            "byte chunk in text",
        );
    }

    #[test]
    fn a_character_split_across_text_chunks_is_malformed() {
        let chunks = Cbor::new()
            .raw(&[0x7f, 0x61, 0xc3, 0x61, 0xa9, 0xff])
            .done();
        assert_malformed(
            RequestBody::decode(Opcode::EncodeReq, &encode_with_text_item(&chunks)),
            "é split across two chunks",
        );
    }

    #[test]
    fn an_unterminated_indefinite_item_is_malformed() {
        let ping = ping_body(5).encode();
        let open_map = Cbor::new().raw(&[0xbf]).raw(&ping[1..]).done();
        assert_malformed(RequestBody::decode(Opcode::Ping, &open_map), "open map");

        let open_text = Cbor::new()
            .raw(&[0xa1])
            .text("text")
            .raw(&[0x7f])
            .text("he")
            .done();
        assert_malformed(
            RequestBody::decode(Opcode::EncodeReq, &open_text),
            "open text",
        );

        let break_as_value = Cbor::new()
            .raw(&[0xbf])
            .text("client_timestamp_unix_nanos")
            .raw(&[0xff])
            .done();
        assert_malformed(
            RequestBody::decode(Opcode::Ping, &break_as_value),
            "break in value position",
        );
    }

    #[test]
    fn a_nested_indefinite_text_chunk_is_refused() {
        let nested = Cbor::new()
            .raw(&[0x7f, 0x7f])
            .text("hello")
            .raw(&[0xff, 0xff])
            .done();
        assert_malformed(
            RequestBody::decode(Opcode::EncodeReq, &encode_with_text_item(&nested)),
            "nested indefinite chunk",
        );
    }
}

// ---------------------------------------------------------------------------
// Nesting depth.
// ---------------------------------------------------------------------------

mod nesting {
    use super::*;

    #[test]
    fn nesting_under_the_recursion_limit_is_accepted_and_past_it_refused() {
        let shallow = unknown_key_holding(&nested_arrays(200));
        assert_eq!(
            RequestEnvelope::decode_prefix(&shallow),
            Ok((RequestEnvelope::default(), [].as_slice()))
        );
        let deep = unknown_key_holding(&nested_arrays(300));
        assert_malformed(
            RequestEnvelope::decode_prefix(&deep),
            "300 levels in the request envelope",
        );
    }

    #[test]
    fn a_hundred_thousand_deep_array_or_map_is_refused_without_overflowing() {
        let arrays = unknown_key_holding(&nested_arrays(100_000));
        let maps = unknown_key_holding(
            &Cbor::new()
                .repeat(&[0xa1, 0x61, b'a'], 100_000)
                .raw(&[0x00])
                .done(),
        );
        for (case, bytes) in [("arrays", arrays), ("maps", maps)] {
            assert_malformed(
                RequestBody::decode(Opcode::SpaceStatusReq, &bytes),
                &format!("SPACE_STATUS, {case}"),
            );
            assert_malformed(
                RequestBody::decode(Opcode::Ping, &bytes),
                &format!("PING, {case}"),
            );
        }
        assert_malformed(
            RequestBody::decode(Opcode::Ping, &nested_arrays(100_000)),
            "top-level arrays",
        );
    }

    #[test]
    fn a_deep_trace_context_is_refused_and_a_shallow_malformed_one_is_kept_as_invalid() {
        let with_context = |context: &[u8]| {
            Cbor::new()
                .raw(&[0xa1])
                .text("trace_context")
                .raw(context)
                .raw(&[0xa0])
                .done()
        };
        assert_malformed(
            RequestEnvelope::decode_prefix(&with_context(&nested_arrays(100_000))),
            "100k-deep trace context",
        );

        let shallow = with_context(&[0x05]);
        let (envelope, body) =
            RequestEnvelope::decode_prefix(&shallow).expect("malformed context is tolerated");
        assert_eq!(
            envelope.trace_context,
            Some(TraceContext {
                traceparent: [0; 55],
                tracestate: None,
            })
        );
        assert_eq!(envelope.trace_context.unwrap().parent(), None);
        assert_eq!(body, [0xa0]);
    }

    #[test]
    fn a_tag_chain_on_a_known_field_is_skipped_iteratively_and_on_an_ignored_value_is_bounded() {
        let ping = Cbor::new()
            .raw(&[0xa1])
            .text("client_timestamp_unix_nanos")
            .repeat(&[0xc6], 100_000)
            .raw(&[0x05])
            .done();
        assert_eq!(RequestBody::decode(Opcode::Ping, &ping), Ok(ping_body(5)));

        let ignored =
            unknown_key_holding(&Cbor::new().repeat(&[0xc6], 100_000).raw(&[0x05]).done());
        assert_malformed(
            RequestEnvelope::decode_prefix(&ignored),
            "tags under an ignored key",
        );
    }
}

// ---------------------------------------------------------------------------
// Declared lengths and counts larger than the bytes present.
// ---------------------------------------------------------------------------

mod declared_lengths {
    use super::*;

    const U64_MAX_BE: [u8; 8] = [0xff; 8];

    #[test]
    fn a_text_declaring_u64_max_bytes_allocates_only_what_arrives() {
        let bytes = Cbor::new()
            .raw(&[0xa1])
            .text("text")
            .raw(&[0x7b])
            .raw(&U64_MAX_BE)
            .raw(b"abc")
            .done();
        let (result, peak) = peak_allocation(|| RequestBody::decode(Opcode::EncodeReq, &bytes));
        assert_malformed(result, "lying text length");
        assert!(peak < SMALL_ALLOCATION, "allocated {peak} bytes");
    }

    #[test]
    fn a_byte_string_declaring_u64_max_bytes_allocates_only_what_arrives() {
        let bytes = Cbor::new()
            .raw(&[0xa1])
            .text("txn_id")
            .raw(&[0x5b])
            .raw(&U64_MAX_BE)
            .raw(b"abc")
            .done();
        let (result, peak) = peak_allocation(|| RequestBody::decode(Opcode::EncodeReq, &bytes));
        assert_malformed(result, "lying byte-string length");
        assert!(peak < SMALL_ALLOCATION, "allocated {peak} bytes");
    }

    #[test]
    fn a_map_declaring_u64_max_entries_allocates_nothing_for_them() {
        let bytes = Cbor::new().raw(&[0xbb]).raw(&U64_MAX_BE).done();
        for op in [Opcode::SpaceStatusReq, Opcode::EncodeReq] {
            let (result, peak) = peak_allocation(|| RequestBody::decode(op, &bytes));
            assert_malformed(result, &format!("{op:?} lying map count"));
            assert!(peak < SMALL_ALLOCATION, "{op:?} allocated {peak} bytes");
        }
    }

    #[test]
    fn a_four_billion_item_array_preallocates_at_most_one_mebibyte() {
        let bytes = Cbor::new()
            .raw(&[0xa1])
            .text("kinds")
            .head(4, 1 << 32)
            .done();
        let (result, peak) = peak_allocation(|| RequestBody::decode(Opcode::RecallReq, &bytes));
        assert_malformed(result, "lying kinds count");
        assert!(peak <= SERDE_PREALLOC_CAP, "allocated {peak} bytes");
    }

    #[test]
    fn an_evidence_id_list_clamps_its_preallocation_to_sixty_four_ids() {
        let bytes = Cbor::new()
            .raw(&[0xa1])
            .text("evidence")
            .raw(&[0xa1])
            .text("Inline")
            .head(4, 1 << 32)
            .done();
        let (result, peak) =
            peak_allocation(|| RequestBody::decode(Opcode::StatementCreateReq, &bytes));
        assert_malformed(result, "lying evidence count");
        assert!(peak <= 4096, "allocated {peak} bytes for 64 x 16-byte ids");
    }

    #[test]
    fn a_trace_context_declaring_u64_max_entries_buffers_at_most_one_mebibyte() {
        let bytes = Cbor::new()
            .raw(&[0xa1])
            .text("trace_context")
            .raw(&[0xbb])
            .raw(&U64_MAX_BE)
            .done();
        let (result, peak) = peak_allocation(|| RequestEnvelope::decode_prefix(&bytes).map(|_| ()));
        assert_malformed(result, "lying trace-context count");
        assert!(peak <= SERDE_PREALLOC_CAP, "allocated {peak} bytes");
    }
}

// ---------------------------------------------------------------------------
// UTF-8.
// ---------------------------------------------------------------------------

mod utf8 {
    use super::*;

    fn encode_with_raw_text(raw: &[u8]) -> Vec<u8> {
        Cbor::new()
            .raw(&[0xa3])
            .text("text")
            .head(3, raw.len() as u64)
            .raw(raw)
            .text("session_id")
            .raw(&[0x07])
            .text("txn_id")
            .raw(&[0xf6])
            .done()
    }

    #[test]
    fn invalid_utf8_text_is_malformed() {
        let cases: [(&str, &[u8]); 8] = [
            ("0xff", &[0xff]),
            ("0xfe", &[0xfe]),
            ("lone continuation", &[0x80]),
            ("overlong NUL", &[0xc0, 0x80]),
            ("UTF-16 surrogate", &[0xed, 0xa0, 0x80]),
            ("above U+10FFFF", &[0xf4, 0x90, 0x80, 0x80]),
            ("truncated sequence at the end", b"ok\xc3"),
            ("invalid in the middle", b"ab\xffcd"),
        ];
        for (case, raw) in cases {
            assert_malformed(
                RequestBody::decode(Opcode::EncodeReq, &encode_with_raw_text(raw)),
                case,
            );
        }
        assert!(
            RequestBody::decode(Opcode::EncodeReq, &encode_with_raw_text("é€😀".as_bytes()))
                .is_ok(),
            "valid multibyte text decodes"
        );
    }

    #[test]
    fn invalid_utf8_in_a_map_key_or_nested_field_is_malformed() {
        let key = vec![0xa1, 0x62, 0xc3, 0x28, 0x05];
        assert_malformed(RequestBody::decode(Opcode::Ping, &key), "PING body key");
        assert_malformed(
            RequestBody::decode(Opcode::SpaceStatusReq, &key),
            "SPACE_STATUS body key",
        );

        let nested = Cbor::new()
            .raw(&[0xa1])
            .text("act_as")
            .raw(&[0xa2])
            .text("namespace")
            .raw(&[0x62, 0xc3, 0x28])
            .text("space")
            .text("s")
            .done();
        assert_malformed(
            RequestBody::decode(Opcode::SpaceStatusReq, &nested),
            "act_as.namespace",
        );
    }

    #[test]
    fn invalid_utf8_past_the_decoders_read_window_is_malformed() {
        for at in [4095, 4096, 4500, 4999] {
            let mut raw = vec![b'a'; 5000];
            raw[at] = 0xff;
            assert_malformed(
                RequestBody::decode(Opcode::EncodeReq, &encode_with_raw_text(&raw)),
                &format!("0xff at byte {at}"),
            );
        }
    }

    #[test]
    fn a_character_straddling_the_read_window_round_trips() {
        for text in [
            format!("{}é{}", "a".repeat(4095), "b".repeat(10)),
            format!("{}€{}", "a".repeat(4094), "b".repeat(10)),
            format!("{}😀", "a".repeat(4093)),
        ] {
            let body = RequestBody::Encode(encode_request(&text));
            assert_eq!(
                RequestBody::decode(Opcode::EncodeReq, &body.encode()),
                Ok(body)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Integers at their edges.
// ---------------------------------------------------------------------------

mod integers {
    use super::*;

    fn ping_raw(raw: &[u8]) -> Vec<u8> {
        Cbor::new()
            .raw(&[0xa1])
            .text("client_timestamp_unix_nanos")
            .raw(raw)
            .done()
    }

    #[test]
    fn a_u64_field_takes_every_encoding_of_an_in_range_value_and_refuses_the_rest() {
        let cases: Vec<(&str, Vec<u8>, Option<u64>)> = vec![
            ("zero", cbor(&uint(0)), Some(0)),
            ("u64::MAX", cbor(&uint(u64::MAX)), Some(u64::MAX)),
            (
                "non-minimal 8-byte head",
                vec![0x1b, 0, 0, 0, 0, 0, 0, 0, 5],
                Some(5),
            ),
            ("non-minimal 1-byte head", vec![0x18, 5], Some(5)),
            (
                "bignum of a small value",
                cbor(&tagged(2, Value::Bytes(vec![5]))),
                Some(5),
            ),
            (
                "bignum of u64::MAX",
                cbor(&tagged(2, Value::Bytes(vec![0xff; 8]))),
                Some(u64::MAX),
            ),
            (
                "semantic tag around an integer",
                cbor(&tagged(1, uint(42))),
                Some(42),
            ),
            (
                "bignum of 2^64",
                cbor(&tagged(2, Value::Bytes(vec![1, 0, 0, 0, 0, 0, 0, 0, 0]))),
                None,
            ),
            ("negative one", cbor(&int(-1)), None),
            ("i64::MIN", cbor(&int(i64::MIN)), None),
            (
                "negative bignum",
                cbor(&tagged(3, Value::Bytes(vec![0]))),
                None,
            ),
            ("float", cbor(&Value::Float(5.0)), None),
            ("text", cbor(&Value::Text("5".into())), None),
            ("bool", cbor(&Value::Bool(true)), None),
            ("null", vec![0xf6], None),
        ];
        for (case, raw, expected) in cases {
            let result = RequestBody::decode(Opcode::Ping, &ping_raw(&raw));
            match expected {
                Some(stamp) => assert_eq!(result, Ok(ping_body(stamp)), "{case}"),
                None => assert_malformed(result, case),
            }
        }
    }

    #[test]
    fn a_u32_field_takes_u32_max_and_refuses_one_more() {
        let over = uint(u64::from(u32::MAX) + 1);
        let cancel = RequestBody::CancelStream(CancelStreamRequest {
            target_stream_id: 3,
            reason: CancellationReason::ClientUnneeded,
        });
        for (body, key) in [
            (txn_begin_body(), "timeout_seconds"),
            (cancel, "target_stream_id"),
        ] {
            let op = body.opcode();
            let at_max =
                RequestBody::decode(op, &with_field(&body, key, uint(u64::from(u32::MAX))));
            assert!(at_max.is_ok(), "{op:?} {key} = u32::MAX: {at_max:?}");
            assert_malformed(
                RequestBody::decode(op, &with_field(&body, key, over.clone())),
                &format!("{op:?} {key} = u32::MAX + 1"),
            );
            assert_malformed(
                RequestBody::decode(op, &with_field(&body, key, int(-1))),
                &format!("{op:?} {key} = -1"),
            );
        }
    }

    #[test]
    fn a_u128_memory_id_spans_plain_and_bignum_forms_and_refuses_overflow() {
        let base = forget_body(1);
        let cases: Vec<(&str, Value, Option<u128>)> = vec![
            ("u64::MAX plain", uint(u64::MAX), Some(u128::from(u64::MAX))),
            (
                "2^64 as bignum",
                tagged(2, Value::Bytes(vec![1, 0, 0, 0, 0, 0, 0, 0, 0])),
                Some(1 << 64),
            ),
            (
                "u128::MAX as bignum",
                tagged(2, Value::Bytes(vec![0xff; 16])),
                Some(u128::MAX),
            ),
            (
                "bignum padded with leading zeros",
                tagged(2, Value::Bytes([vec![0; 20], vec![7]].concat())),
                Some(7),
            ),
            (
                "17 significant bytes",
                tagged(2, Value::Bytes([vec![1], vec![0; 16]].concat())),
                None,
            ),
            ("negative bignum", tagged(3, Value::Bytes(vec![1])), None),
            ("negative", int(-1), None),
            (
                "bignum around text",
                tagged(2, Value::Text("1".into())),
                None,
            ),
        ];
        for (case, value, expected) in cases {
            let result =
                RequestBody::decode(Opcode::ForgetReq, &with_field(&base, "memory_id", value));
            match expected {
                Some(id) => assert_eq!(result, Ok(forget_body(id)), "{case}"),
                None => assert_malformed(result, case),
            }
        }
    }

    #[test]
    fn a_closed_enum_refuses_every_value_outside_its_discriminants() {
        let forget = forget_body(1);
        let hard = RequestBody::Forget(ForgetRequest {
            mode: ForgetMode::Hard,
            ..match forget_body(1) {
                RequestBody::Forget(f) => f,
                _ => unreachable!(),
            }
        });
        assert_eq!(
            RequestBody::decode(Opcode::ForgetReq, &with_field(&forget, "mode", uint(1))),
            Ok(hard)
        );
        for (case, value) in [
            ("2", uint(2)),
            ("256", uint(256)),
            ("-1", int(-1)),
            ("variant name", Value::Text("Soft".into())),
        ] {
            assert_malformed(
                RequestBody::decode(Opcode::ForgetReq, &with_field(&forget, "mode", value)),
                &format!("forget mode {case}"),
            );
        }

        let link = link_body(0.5);
        let kinds = edge_kinds();
        let link_kind =
            |value: Value| RequestBody::decode(Opcode::LinkReq, &with_field(&link, "kind", value));
        for kind in kinds {
            match link_kind(uint(u64::from(kind as u8))) {
                Ok(RequestBody::Link(decoded)) => assert_eq!(decoded.kind, kind),
                other => panic!("edge kind {kind:?}: expected a LINK body, got {other:?}"),
            }
        }
        let outside = (0..=u64::from(u16::MAX))
            .chain([u64::from(u32::MAX), u64::MAX])
            .filter(|value| !kinds.iter().any(|kind| u64::from(*kind as u8) == *value));
        for value in outside {
            assert_malformed(link_kind(uint(value)), &format!("edge kind {value}"));
        }
        for (case, value) in [
            ("-1", int(-1)),
            ("variant name", Value::Text("Caused".into())),
        ] {
            assert_malformed(link_kind(value), &format!("edge kind {case}"));
        }
    }

    /// Every edge kind the wire defines. The match is exhaustive, so a new
    /// kind does not compile until it is matched here, and a kind matched but
    /// not listed decodes where the closed-enum test expects a refusal.
    fn edge_kinds() -> [EdgeKindWire; 10] {
        let kinds = [
            EdgeKindWire::Caused,
            EdgeKindWire::FollowedBy,
            EdgeKindWire::DerivedFrom,
            EdgeKindWire::SimilarTo,
            EdgeKindWire::Contradicts,
            EdgeKindWire::Supports,
            EdgeKindWire::References,
            EdgeKindWire::PartOf,
            EdgeKindWire::Supersedes,
            EdgeKindWire::ContinuedBy,
        ];
        for kind in kinds {
            match kind {
                EdgeKindWire::Caused
                | EdgeKindWire::FollowedBy
                | EdgeKindWire::DerivedFrom
                | EdgeKindWire::SimilarTo
                | EdgeKindWire::Contradicts
                | EdgeKindWire::Supports
                | EdgeKindWire::References
                | EdgeKindWire::PartOf
                | EdgeKindWire::Supersedes
                | EdgeKindWire::ContinuedBy => {}
            }
        }
        kinds
    }
}

// ---------------------------------------------------------------------------
// Floats.
// ---------------------------------------------------------------------------

mod floats {
    use super::*;

    fn link_with_raw_weight(raw: &[u8]) -> Vec<u8> {
        Cbor::new()
            .raw(&[0xa5])
            .text("source")
            .raw(&[0x01])
            .text("target")
            .raw(&[0x02])
            .text("kind")
            .raw(&[0x00])
            .text("weight")
            .raw(raw)
            .text("txn_id")
            .raw(&[0xf6])
            .done()
    }

    fn weight_of(result: Result<RequestBody, ProtocolError>, case: &str) -> f32 {
        match result {
            Ok(RequestBody::Link(link)) => link.weight,
            other => panic!("{case}: expected a LINK body, got {other:?}"),
        }
    }

    #[test]
    fn a_float_field_accepts_every_cbor_float_width() {
        let cases: [(&str, &[u8], f32); 6] = [
            ("half 1.0", &[0xf9, 0x3c, 0x00], 1.0),
            ("single 1.0", &[0xfa, 0x3f, 0x80, 0x00, 0x00], 1.0),
            ("double 1.0", &[0xfb, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0], 1.0),
            ("half -0.0", &[0xf9, 0x80, 0x00], -0.0),
            (
                "smallest half subnormal, 2^-24",
                &[0xf9, 0x00, 0x01],
                f32::from_bits(0x3380_0000),
            ),
            ("single f32::MAX", &[0xfa, 0x7f, 0x7f, 0xff, 0xff], f32::MAX),
        ];
        for (case, raw, expected) in cases {
            let weight = weight_of(
                RequestBody::decode(Opcode::LinkReq, &link_with_raw_weight(raw)),
                case,
            );
            assert_eq!(weight.to_bits(), expected.to_bits(), "{case}");
        }
    }

    #[test]
    fn a_float_field_refuses_integers_and_simple_values() {
        let cases: [(&str, &[u8]); 6] = [
            ("integer 1", &[0x01]),
            ("negative integer", &[0x20]),
            ("undefined", &[0xf7]),
            ("null", &[0xf6]),
            ("true", &[0xf5]),
            ("text", &[0x61, b'1']),
        ];
        for (case, raw) in cases {
            assert_malformed(
                RequestBody::decode(Opcode::LinkReq, &link_with_raw_weight(raw)),
                case,
            );
        }
    }

    #[test]
    fn non_finite_request_floats_decode_for_the_handler_and_wide_doubles_narrow() {
        let base = link_body(0.5);
        let decoded = |value: f64| {
            weight_of(
                RequestBody::decode(
                    Opcode::LinkReq,
                    &with_field(&base, "weight", Value::Float(value)),
                ),
                &format!("weight {value}"),
            )
        };
        assert!(decoded(f64::NAN).is_nan());
        assert_eq!(decoded(f64::INFINITY), f32::INFINITY);
        assert_eq!(decoded(f64::NEG_INFINITY), f32::NEG_INFINITY);
        assert_eq!(
            decoded(1e300),
            f32::INFINITY,
            "past f32::MAX narrows to +inf"
        );
        assert_eq!(decoded(-1e300), f32::NEG_INFINITY);
        assert_eq!(
            decoded(1e-50).to_bits(),
            0.0f32.to_bits(),
            "underflows to +0"
        );

        let similar = strict_bodies()
            .into_iter()
            .find(|b| b.opcode() == Opcode::MemorySimilarReq)
            .expect("MEMORY_SIMILAR sample");
        match RequestBody::decode(
            Opcode::MemorySimilarReq,
            &with_field(&similar, "min_score", Value::Float(f64::NAN)),
        ) {
            Ok(RequestBody::MemorySimilar(r)) => {
                assert!(r.min_score.is_some_and(f32::is_nan));
            }
            other => panic!("NaN min_score: {other:?}"),
        }
    }

    #[test]
    fn a_recall_path_refuses_a_non_finite_score_at_decode() {
        let anchor = PathAnchorWire {
            entity: EntityRefWire {
                id: [1; 16],
                name: None,
                kind: None,
            },
            operand: 0,
            ambiguous: false,
        };
        let completion = PathCompletionWire::Partial {
            reached: 0,
            of: 1,
            stop: PathStopWire::Deadline,
        };
        let path = |score: f32| {
            PathView::new(anchor.clone(), Capped::default(), completion, score, 0)
                .expect("a partial path with no edges")
        };
        let entries = match to_value(&path(0.5)) {
            Value::Map(entries) => entries,
            other => panic!("path as map: {other:?}"),
        };
        let with_score = |score: Value| {
            let mut e = entries.clone();
            set_entry(&mut e, "score", score);
            ciborium::from_reader::<PathView, _>(cbor(&Value::Map(e)).as_slice())
        };

        assert_eq!(with_score(Value::Float(0.25)).ok(), Some(path(0.25)));
        for (case, score) in [
            ("NaN", f64::NAN),
            ("+inf", f64::INFINITY),
            ("-inf", f64::NEG_INFINITY),
            ("a double past f32::MAX", 1e300),
        ] {
            assert!(with_score(Value::Float(score)).is_err(), "score {case}");
        }
    }

    #[test]
    fn the_raw_vector_section_carries_every_lane_bit_exactly_and_refuses_a_partial_lane() {
        let lanes = [
            f32::NAN,
            f32::from_bits(0x7fc0_0001),
            f32::INFINITY,
            -0.0,
            f32::from_bits(1),
            f32::MAX,
        ];
        let request = EncodeVectorDirectRequest {
            text: "v".into(),
            source_context: None,
            vector: lanes.to_vec(),
            model_fingerprint: [9; 16],
            session_id: u64::MAX,
            kind: MemoryKindWire::Semantic,
            salience_hint: 1.0,
            edges: vec![EdgeRequest {
                target: u128::MAX,
                kind: EdgeKindWire::Supersedes,
                weight: -1.0,
            }],
            txn_id: None,
            deduplicate: true,
            act_as: Some(act_as()),
        };
        let bytes = RequestBody::EncodeVectorDirect(request.clone()).encode();
        let decoded = match RequestBody::decode(Opcode::EncodeVectorDirectReq, &bytes) {
            Ok(RequestBody::EncodeVectorDirect(d)) => d,
            other => panic!("vector direct: {other:?}"),
        };
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&decoded.vector), bits(&lanes));
        assert_eq!(
            EncodeVectorDirectRequest {
                vector: Vec::new(),
                ..decoded
            },
            EncodeVectorDirectRequest {
                vector: Vec::new(),
                ..request.clone()
            }
        );

        for extra in 1..=3 {
            let mut ragged = bytes.clone();
            ragged.extend(std::iter::repeat_n(0u8, extra));
            assert_malformed(
                RequestBody::decode(Opcode::EncodeVectorDirectReq, &ragged),
                &format!("{extra} stray bytes"),
            );
        }

        let mut longer = bytes.clone();
        longer.extend_from_slice(&2.5f32.to_le_bytes());
        match RequestBody::decode(Opcode::EncodeVectorDirectReq, &longer) {
            Ok(RequestBody::EncodeVectorDirect(d)) => {
                assert_eq!(d.vector.len(), lanes.len() + 1);
                assert_eq!(d.vector.last(), Some(&2.5));
            }
            other => panic!("one more lane: {other:?}"),
        }

        let no_vector = RequestBody::EncodeVectorDirect(EncodeVectorDirectRequest {
            vector: Vec::new(),
            ..request
        });
        assert_eq!(
            RequestBody::decode(Opcode::EncodeVectorDirectReq, &no_vector.encode()),
            Ok(no_vector),
            "the dimension is the handler's to refuse"
        );
    }
}

// ---------------------------------------------------------------------------
// Round trips at the boundaries.
// ---------------------------------------------------------------------------

mod round_trip {
    use super::*;

    fn boundary_requests() -> Vec<RequestBody> {
        let wide_act_as = ActAs {
            namespace: String::new(),
            space: String::new(),
            subject: "~".repeat(256),
            grant: u32::MAX,
        };
        vec![
            ping_body(0),
            ping_body(u64::MAX),
            RequestBody::ClientPong(ClientPongRequest {
                server_timestamp_unix_nanos: u64::MAX,
                client_timestamp_unix_nanos: 0,
            }),
            RequestBody::Bye(ByeRequest { reason: None }),
            RequestBody::Bye(ByeRequest {
                reason: Some(String::new()),
            }),
            RequestBody::Bye(ByeRequest {
                reason: Some("é".repeat(1000)),
            }),
            RequestBody::CancelStream(CancelStreamRequest {
                target_stream_id: u32::MAX,
                reason: CancellationReason::Other(String::new()),
            }),
            RequestBody::CancelStream(CancelStreamRequest {
                target_stream_id: 0,
                reason: CancellationReason::ClientUnneeded,
            }),
            RequestBody::Encode(EncodeRequest {
                text: String::new(),
                session_id: u64::MAX,
                txn_id: Some([0xff; 16]),
                source_context: None,
                act_as: Some(wide_act_as.clone()),
                wait: WaitMode::Derived,
                allow_duplicates: true,
            }),
            RequestBody::Encode(encode_request(&"x".repeat(1 << 16))),
            forget_body(0),
            forget_body(u128::from(u64::MAX)),
            forget_body(u128::from(u64::MAX) + 1),
            RequestBody::Forget(ForgetRequest {
                memory_id: u128::MAX,
                mode: ForgetMode::Hard,
                txn_id: Some([0; 16]),
                act_as: Some(act_as()),
            }),
            RequestBody::Link(LinkRequest {
                source: u128::MAX,
                target: 0,
                kind: EdgeKindWire::Supersedes,
                weight: f32::MAX,
                txn_id: Some([0xff; 16]),
                act_as: Some(wide_act_as),
            }),
            link_body(f32::MIN_POSITIVE),
            link_body(-1.0),
            link_body(f32::from_bits(1)),
            RequestBody::MemoryGet(MemoryGetRequest {
                memory_id: u128::MAX,
                act_as: None,
            }),
            RequestBody::MemorySimilar(MemorySimilarRequest {
                memory_id: 1,
                limit: Some(u32::MAX),
                min_score: Some(f32::MIN_POSITIVE),
                same_speaker: true,
                act_as: Some(act_as()),
            }),
            RequestBody::SessionGet(SessionGetRequest {
                session_id: u64::MAX,
                act_as: None,
            }),
            RequestBody::SessionCreate(SessionCreateRequest {
                session_id: u64::MAX,
                title: Some(String::new()),
                act_as: None,
            }),
            RequestBody::SessionDelete(SessionDeleteRequest {
                session_id: 1,
                hard: true,
                act_as: Some(act_as()),
            }),
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id: [0; 16],
                timeout_seconds: 0,
                act_as: None,
            }),
            RequestBody::TxnBegin(TxnBeginRequest {
                txn_id: [0xff; 16],
                timeout_seconds: u32::MAX,
                act_as: Some(act_as()),
            }),
            RequestBody::TxnCommit(TxnCommitRequest {
                txn_id: [0xff; 16],
                act_as: None,
            }),
            RequestBody::TxnAbort(TxnAbortRequest {
                txn_id: [0; 16],
                act_as: None,
            }),
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: Some(Vec::new()),
                act_as: None,
                extraction: ExtractionMode::Disabled,
            }),
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: Some(vec![0xff; 300]),
                act_as: Some(act_as()),
                extraction: ExtractionMode::Enabled,
            }),
            RequestBody::SpaceStatus(SpaceStatusRequest::default()),
            RequestBody::SpaceState(SpaceStateRequest::default()),
            RequestBody::SpaceDelete(SpaceDeleteRequest {
                act_as: Some(act_as()),
            }),
            RequestBody::GetCapabilities(GetCapabilitiesRequest::default()),
        ]
    }

    #[test]
    fn request_bodies_round_trip_at_their_boundaries_and_reencode_identically() {
        for body in boundary_requests() {
            let op = body.opcode();
            let bytes = body.encode();
            let decoded = RequestBody::decode(op, &bytes);
            assert_eq!(decoded.as_ref(), Ok(&body), "{op:?}");
            assert_eq!(
                decoded.unwrap().encode(),
                bytes,
                "{op:?} re-encodes identically"
            );
        }
    }

    #[test]
    fn response_bodies_round_trip_at_their_boundaries_and_reencode_identically() {
        let bodies = [
            ResponseBody::Pong(PongResponse {
                client_timestamp_unix_nanos: u64::MAX,
                server_timestamp_unix_nanos: 0,
            }),
            ResponseBody::ServerPing(ServerPingResponse {
                server_timestamp_unix_nanos: u64::MAX,
            }),
            ResponseBody::CancelStreamAck(CancelStreamAck {
                target_stream_id: u32::MAX,
                cancelled_at_unix_nanos: u64::MAX,
            }),
            ResponseBody::Error(ErrorResponse {
                code: ErrorCodeWire::InvalidArgument,
                category: ErrorCategoryWire::Validation,
                message: String::new(),
                details: None,
                retry_after_ms: None,
            }),
            ResponseBody::Error(ErrorResponse {
                code: ErrorCodeWire::InvalidArgument,
                category: ErrorCategoryWire::Validation,
                message: "ü".repeat(4096),
                details: Some(ErrorDetails {
                    field: Some(String::new()),
                    expected: Some("x".repeat(300)),
                    actual: Some("é".into()),
                    lifecycle_reason: Some(MemoryLifecycleReason::HardForgotten),
                }),
                retry_after_ms: Some(u32::MAX),
            }),
            ResponseBody::SessionCreate(SessionCreateResponse {
                space_id: [0xff; 16],
                session_id: u64::MAX,
                created: false,
                created_at_unix_nanos: u64::MAX,
                last_active_unix_nanos: 0,
                memory_count: u32::MAX,
            }),
        ];
        for body in bodies {
            let op = body.opcode();
            let bytes = body.encode();
            let decoded = ResponseBody::decode(op, &bytes);
            assert_eq!(decoded.as_ref(), Ok(&body), "{op:?}");
            assert_eq!(
                decoded.unwrap().encode(),
                bytes,
                "{op:?} re-encodes identically"
            );
        }
    }

    #[test]
    fn a_full_request_frame_round_trips_at_its_header_and_envelope_boundaries() {
        let envelope = RequestEnvelope {
            idempotency_key: Some([0xff; 16]),
            client_request_id: Some(
                ClientRequestId::try_from("x".repeat(128)).expect("128 bytes is the maximum"),
            ),
            timeout_ms: NonZeroU32::new(u32::MAX),
            trace_context: None,
        };
        let body = RequestBody::Forget(ForgetRequest {
            memory_id: u128::MAX,
            mode: ForgetMode::Hard,
            txn_id: Some([0xff; 16]),
            act_as: Some(act_as()),
        });
        let wire = request_wire(&envelope, &body, 0xe0, u32::MAX);
        let (header, got_envelope, got_body) = decode_request_frame(&wire).expect("round trip");
        assert_eq!(header.flags_u8(), 0xe0);
        assert_eq!(header.stream_id_u32(), u32::MAX);
        assert_eq!(header.opcode_u16(), Opcode::ForgetReq.as_u16());
        assert_eq!(got_envelope, envelope);
        assert_eq!(got_body, body);
    }
}
