//! Frame envelope: the 31-byte [`Header`] together with its raw payload bytes.
//!
//! The frame codec stores the payload as `Vec<u8>`. Typed payload codecs
//! interpret structured data and raw vector bytes.
//!
//! [`Frame::encode`] is the canonical sealing point: it recomputes
//! `payload_len`, `payload_crc32c`, and `header_crc32c` so callers don't have
//! to keep them in sync manually. [`Frame::decode`] parses one frame off the
//! front of a byte stream and returns the unconsumed tail so callers can run
//! it in a loop.

use crate::codec::crc::payload_crc;
use crate::codec::header::Header;
use crate::error::ProtocolError;
use crate::{HEADER_SIZE, MAX_PAYLOAD_BYTES};

/// One wire frame: a header plus its payload bytes.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Frame {
    pub header: Header,
    pub payload: Vec<u8>,
}

impl Frame {
    /// Build a `Frame` for the given opcode/flags/stream/payload, with all
    /// length and CRC fields filled in. The returned frame is wire-ready;
    /// `encode` will produce a byte sequence that re-validates.
    ///
    /// # Panics
    ///
    /// Panics if `payload.len()` exceeds [`MAX_PAYLOAD_BYTES`]. Use `new` for
    /// payloads whose bounds are enforced by the caller, such as fixed-shape
    /// control frames and tests. Use [`Frame::try_new`] for payloads whose
    /// size can be influenced by a client.
    #[must_use]
    pub fn new(opcode: u16, flags: u8, stream_id: u32, payload: Vec<u8>) -> Self {
        assert!(
            payload.len() <= MAX_PAYLOAD_BYTES,
            "payload length {} exceeds 24-bit max",
            payload.len()
        );
        #[allow(clippy::cast_possible_truncation)]
        let mut header = Header::new(opcode, flags, stream_id, payload.len() as u32);
        header.payload_crc32c = payload_crc(&payload).to_be_bytes();
        header.seal();
        Self { header, payload }
    }

    /// Build a `Frame`, reporting rather than panicking when the payload is
    /// larger than the 24-bit length field can describe.
    ///
    /// This is the constructor for any frame whose payload size is a function
    /// of data the client influenced — a response body carrying rows, memory
    /// text, or graph nodes, where the per-item bounds multiply out past the
    /// frame cap. `new` asserts in that case and the release profile aborts on
    /// panic, so an oversize response would take the process down instead of
    /// failing one request.
    pub fn try_new(
        opcode: u16,
        flags: u8,
        stream_id: u32,
        payload: Vec<u8>,
    ) -> Result<Self, ProtocolError> {
        if payload.len() > MAX_PAYLOAD_BYTES {
            return Err(ProtocolError::OversizePayload {
                len: u32::try_from(payload.len()).unwrap_or(u32::MAX),
                max: u32::try_from(MAX_PAYLOAD_BYTES).unwrap_or(u32::MAX),
            });
        }
        Ok(Self::new(opcode, flags, stream_id, payload))
    }

    /// Serialize the frame to a wire-ready byte vector.
    ///
    /// `payload_len`, `payload_crc32c`, and `header_crc32c` are recomputed
    /// from `self.payload` — callers may freely mutate `self.header.opcode`,
    /// `flags`, or `stream_id` without resealing first.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut h = self.header;
        #[allow(clippy::cast_possible_truncation)]
        let len_be = (self.payload.len() as u32).to_be_bytes();
        h.payload_len = [len_be[1], len_be[2], len_be[3]];
        h.payload_crc32c = payload_crc(&self.payload).to_be_bytes();
        h.seal();

        let mut out = Vec::with_capacity(HEADER_SIZE + self.payload.len());
        out.extend_from_slice(bytemuck::bytes_of(&h));
        out.extend_from_slice(&self.payload);
        out
    }

    /// Decode a single frame off the front of `bytes`, returning the frame
    /// and the unconsumed tail.
    ///
    /// Equivalent to [`Frame::decode_with_max`] with the spec's hard 24-bit
    /// payload bound. Higher layers that have negotiated a smaller maximum
    /// should call [`Frame::decode_with_max`] directly.
    pub fn decode(bytes: &[u8]) -> Result<(Self, &[u8]), ProtocolError> {
        #[allow(clippy::cast_possible_truncation)]
        Self::decode_with_max(bytes, MAX_PAYLOAD_BYTES as u32)
    }

    /// Decode one frame, rejecting payloads larger than `max_payload_bytes`.
    ///
    /// `max_payload_bytes` is checked *before* the payload is read, so an
    /// attacker can't force a large allocation by claiming a long payload.
    pub fn decode_with_max(
        bytes: &[u8],
        max_payload_bytes: u32,
    ) -> Result<(Self, &[u8]), ProtocolError> {
        if bytes.len() < HEADER_SIZE {
            return Err(ProtocolError::Truncated {
                have: bytes.len(),
                need: HEADER_SIZE,
            });
        }
        let header_bytes: [u8; HEADER_SIZE] = bytes[..HEADER_SIZE]
            .try_into()
            .expect("invariant: slice is exactly HEADER_SIZE bytes after the length check above");
        let header: Header = bytemuck::cast(header_bytes);
        header.validate()?;

        let payload_len = header.payload_len_u32();
        if payload_len > max_payload_bytes {
            return Err(ProtocolError::OversizePayload {
                len: payload_len,
                max: max_payload_bytes,
            });
        }
        let need = HEADER_SIZE + payload_len as usize;
        if bytes.len() < need {
            return Err(ProtocolError::Truncated {
                have: bytes.len(),
                need,
            });
        }
        let payload_slice = &bytes[HEADER_SIZE..need];

        let stored = u32::from_be_bytes(header.payload_crc32c);
        let actual = payload_crc(payload_slice);
        if stored != actual {
            return Err(ProtocolError::BadPayloadCrc);
        }

        let frame = Self {
            header,
            payload: payload_slice.to_vec(),
        };
        Ok((frame, &bytes[need..]))
    }
}

#[cfg(test)]
mod tests {
    use proptest::collection::vec;
    use proptest::prelude::*;

    use super::*;
    use crate::codec::opcode::Opcode;
    use crate::MAGIC;

    const REQ_SPACE_STATUS_IMPLICIT: &str =
        "42524e46006080660e23f70000000700000200d762db8f0000000000000000a0a0";

    const REQ_SPACE_STATUS_ACT_AS: &str = concat!(
        "42524e46006080aaca55480000000700003d00ba8fa7c60000000000000000a0a1666163745f6173a4696e616d657370",
        "6163656674656e616e74657370616365656e6f746573677375626a65637466726561646572656772616e7402",
    );

    const RESP_SPACE_STATUS_EMPTY: &str = concat!(
        "42524e4600e0804bc70d020000000700031700ba53e71a0000000000000000a2717365727665725f726571756573745f",
        "696450000000000000000000000000000000016772656365697074a7626f701860657370616365501111111111111111",
        "1111111111111111717365727665725f726571756573745f69645000000000000000000000000000000001687265706c",
        "61796564f4697374616765735f7573a068746f74616c5f757300676f7574636f6d65a1646b696e64626f6bb819726163",
        "6365707465645f77726974655f6c736e0073736574746c65645f7468726f7567685f6c736e0067736574746c6564f569",
        "717569657363656e74f571656d62656464696e675f70656e64696e67007265787472616374696f6e5f70656e64696e67",
        "007819656e746974795f7265736f6c7574696f6e5f70656e64696e6700781a73746174656d656e745f696e646578696e",
        "675f70656e64696e6700781b6c65786963616c5f7075626c69636174696f6e5f70656e64696e6700781873746174656d",
        "656e745f766563746f72735f71756575656400781b73746174656d656e745f766563746f72735f696e5f666c69676874",
        "006d6c696e6b735f70656e64696e6700726175746f5f65646765735f70656e64696e67007674656d706f72616c5f6564",
        "6765735f70656e64696e670075636f6e736f6c69646174696f6e5f70656e64696e67006d6661696c65645f7772697465",
        "73006f6f70656e5f7265666572656e6365730074616d626967756f75735f7265666572656e6365730072756e6b657965",
        "645f7265666572656e636573006d726566757365645f6661637473006d66697273745f6661696c757265f66e6c617465",
        "73745f6661696c757265f673736368656d615f726564657269766174696f6ea874736368656d615f67656e6572617469",
        "6f6e5f696458203232323232323232323232323232323232323232323232323232323232323232657374617465646964",
        "6c656d7363616e5f636f6d706c657465f4686578616d696e656400687265706c616365640067736b6970706564006770",
        "656e64696e6700666661696c6564006e70726f63657373696e675f6c6167007570726f63657373696e675f6c61675f62",
        "756467657400",
    );

    const RESP_SPACE_STATUS_BOUNDARIES: &str = concat!(
        "42524e4600e0800d90a5a1000000070003dd002a458ca60000000000000000a2717365727665725f726571756573745f",
        "696450000000000000000000000000000000016772656365697074a7626f701860657370616365501111111111111111",
        "1111111111111111717365727665725f726571756573745f69645000000000000000000000000000000001687265706c",
        "61796564f4697374616765735f7573a068746f74616c5f757300676f7574636f6d65a1646b696e64626f6bb819726163",
        "6365707465645f77726974655f6c736e1bffffffffffffffff73736574746c65645f7468726f7567685f6c736e1b0020",
        "00000000000067736574746c6564f469717569657363656e74f471656d62656464696e675f70656e64696e6716726578",
        "7472616374696f6e5f70656e64696e67177819656e746974795f7265736f6c7574696f6e5f70656e64696e671818781a",
        "73746174656d656e745f696e646578696e675f70656e64696e6718ff781b6c65786963616c5f7075626c69636174696f",
        "6e5f70656e64696e67190100781873746174656d656e745f766563746f72735f71756575656419ffff781b7374617465",
        "6d656e745f766563746f72735f696e5f666c696768741a000100006d6c696e6b735f70656e64696e671a000100017261",
        "75746f5f65646765735f70656e64696e671b00000001000000007674656d706f72616c5f65646765735f70656e64696e",
        "671b002000000000000175636f6e736f6c69646174696f6e5f70656e64696e671bffffffffffffffff6d6661696c6564",
        "5f777269746573026f6f70656e5f7265666572656e6365731bffffffffffffffff74616d626967756f75735f72656665",
        "72656e6365731b000000010000000072756e6b657965645f7265666572656e6365731a000100006d726566757365645f",
        "666163747318186d66697273745f6661696c757265a46977726974655f6c736e1b0020000000000001666d656d626572",
        "1affffffff65737461676504656361757365016e6c61746573745f6661696c757265a46977726974655f6c736e1bffff",
        "ffffffffffff666d656d6265721818657374616765036563617573650273736368656d615f726564657269766174696f",
        "6ea874736368656d615f67656e65726174696f6e5f69645820a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5",
        "a5a5a5a5a5a5a5a5a56573746174656772756e6e696e676d7363616e5f636f6d706c657465f5686578616d696e65641b",
        "ffffffffffffffff687265706c616365641a0001000067736b697070656418186770656e64696e671b00200000000000",
        "01666661696c6564016e70726f63657373696e675f6c61671b00200000000000017570726f63657373696e675f6c6167",
        "5f6275646765741a000f4240",
    );

    const SUBSCRIBE_OPEN: &str = concat!(
        "42524e4600b00002470d380000000700009c00c962440a0000000000000000a2717365727665725f726571756573745f",
        "696450000000000000000000000000000000016772656365697074a7626f701830657370616365501111111111111111",
        "1111111111111111717365727665725f726571756573745f69645000000000000000000000000000000001687265706c",
        "61796564f4697374616765735f7573a068746f74616c5f757300676f7574636f6d65a1646b696e64626f6b",
    );

    const SUBSCRIBE_ACCEPTED: &str = concat!(
        "42524e4600b000ff4a5d850000000700013400b836f4350000000000000000ab6a6576656e745f747970651822696d65",
        "6d6f72795f6964c250fffffffffffffffffffffffffffffffe6a73657373696f6e5f696400647465787460646b696e64",
        "006873616c69656e6365f900007474696d657374616d705f756e69785f6e616e6f7300636c736e006d67726170685f70",
        "61796c6f6164f66c656467655f7061796c6f6164f6676a6f75726e616ca26474797065696c6966656379636c65646461",
        "7461a666637572736f72a26a67656e65726174696f6e501111111111111111111111111111111168706f736974696f6e",
        "1b0020000000000001696d656d6f72795f6964c250fffffffffffffffffffffffffffffffe6977726974655f6c736e1b",
        "0020000000000001666d656d6265721affffffff67617474656d707401657374617465a1657374617465686163636570",
        "746564",
    );

    const SUBSCRIBE_STARTED: &str = concat!(
        "42524e4600b00084b6242a0000000700016b00ed1a958a0000000000000000ab6a6576656e745f747970651822696d65",
        "6d6f72795f6964c250fffffffffffffffffffffffffffffffe6a73657373696f6e5f696400647465787460646b696e64",
        "006873616c69656e6365f900007474696d657374616d705f756e69785f6e616e6f7300636c736e006d67726170685f70",
        "61796c6f6164f66c656467655f7061796c6f6164f6676a6f75726e616ca26474797065696c6966656379636c65646461",
        "7461a666637572736f72a26a67656e65726174696f6e501111111111111111111111111111111168706f736974696f6e",
        "1b0020000000000002696d656d6f72795f6964c250fffffffffffffffffffffffffffffffe6977726974655f6c736e1b",
        "0020000000000001666d656d6265721affffffff67617474656d707401657374617465a2657374617465677374617274",
        "65646a6f626c69676174696f6ea365737461676500646974656d502222222222222222222222222222222265746f6b65",
        "6e1bffffffffffffffff",
    );

    const SUBSCRIBE_COMPLETED: &str = concat!(
        "42524e4600b0005f8dc3340000000700017c00746c5da30000000000000000ab6a6576656e745f747970651822696d65",
        "6d6f72795f6964c250fffffffffffffffffffffffffffffffe6a73657373696f6e5f696400647465787460646b696e64",
        "006873616c69656e6365f900007474696d657374616d705f756e69785f6e616e6f7300636c736e006d67726170685f70",
        "61796c6f6164f66c656467655f7061796c6f6164f6676a6f75726e616ca26474797065696c6966656379636c65646461",
        "7461a666637572736f72a26a67656e65726174696f6e501111111111111111111111111111111168706f736974696f6e",
        "1b0020000000000003696d656d6f72795f6964c250fffffffffffffffffffffffffffffffe6977726974655f6c736e1b",
        "0020000000000001666d656d6265721affffffff67617474656d707401657374617465a365737461746569636f6d706c",
        "657465646a6f626c69676174696f6ea365737461676500646974656d502222222222222222222222222222222265746f",
        "6b656e1bffffffffffffffff65636f756e741b0020000000000001",
    );

    const SUBSCRIBE_LAGGED: &str = concat!(
        "42524e4600b0007d4ecff7000000070000e600b0187ef40000000000000000aa6a6576656e745f7479706518236a7365",
        "7373696f6e5f696400647465787460646b696e64006873616c69656e6365f900007474696d657374616d705f756e6978",
        "5f6e616e6f7300636c736e006d67726170685f7061796c6f6164f66c656467655f7061796c6f6164f6676a6f75726e61",
        "6ca26474797065666c61676765646464617461a366637572736f72a26a67656e65726174696f6e501111111111111111",
        "111111111111111168706f736974696f6e1b00200000000000056c66697273745f6d69737365641b0020000000000004",
        "6b6c6173745f6d69737365641b0020000000000005",
    );

    const SUBSCRIBE_SETTLED: &str = concat!(
        "42524e4600b00029d9620100000007000133001ae66d960000000000000000ab6a6576656e745f747970651822696d65",
        "6d6f72795f6964c250fffffffffffffffffffffffffffffffe6a73657373696f6e5f696400647465787460646b696e64",
        "006873616c69656e6365f900007474696d657374616d705f756e69785f6e616e6f7300636c736e006d67726170685f70",
        "61796c6f6164f66c656467655f7061796c6f6164f6676a6f75726e616ca26474797065696c6966656379636c65646461",
        "7461a666637572736f72a26a67656e65726174696f6e501111111111111111111111111111111168706f736974696f6e",
        "1b0020000000000006696d656d6f72795f6964c250fffffffffffffffffffffffffffffffe6977726974655f6c736e1b",
        "0020000000000001666d656d6265721affffffff67617474656d707401657374617465a165737461746567736574746c",
        "6564",
    );

    const SUBSCRIBE_EOS: &str = "42524e4600b080174e5c380000000700000000000000000000000000000000";

    fn wire_bytes(hex: &str) -> Vec<u8> {
        (0..hex.len())
            .step_by(2)
            .map(|index| u8::from_str_radix(&hex[index..index + 2], 16).expect("golden byte"))
            .collect()
    }

    fn settlement_envelope(op: u16) -> crate::ResponseEnvelope {
        use crate::receipt::{Receipt, ReceiptOutcome};
        use crate::{ResponseEnvelope, ServerRequestId};

        let id = ServerRequestId(1);
        let mut receipt = Receipt::new(op, id, ReceiptOutcome::Ok);
        receipt.space = Some([0x11; 16]);
        ResponseEnvelope {
            server_request_id: id,
            receipt,
            trace_id: None,
        }
    }

    fn check_malformed_schema_status(opcode: crate::Opcode, status: &crate::SpaceStatusResponse) {
        use ciborium::Value;

        let body = crate::cbor::to_cbor_bytes(status);
        let (Value::Map(mut fields), _) =
            crate::cbor::from_cbor_prefix(&body).expect("status CBOR map")
        else {
            panic!("expected status fields");
        };
        let index = fields
            .iter()
            .position(|(key, _)| key.as_text() == Some("schema_rederivation"))
            .expect("schema re-derivation field");
        let (key, Value::Map(progress)) = fields.remove(index) else {
            panic!("expected schema re-derivation fields");
        };
        let decode = |fields| {
            crate::ResponseBody::decode(opcode, &crate::cbor::to_cbor_bytes(&Value::Map(fields)))
        };
        assert!(decode(fields.clone()).is_err(), "missing progress map");
        fields.insert(index, (key, Value::Null));
        assert!(decode(fields.clone()).is_err(), "null progress map");

        for (field, value, case) in [
            ("schema_generation_id", None, "missing generation"),
            (
                "schema_generation_id",
                Some(Value::Bytes(vec![0xa5; 31])),
                "short generation",
            ),
            (
                "schema_generation_id",
                Some(Value::Bytes(vec![0xa5; 33])),
                "long generation",
            ),
            (
                "schema_generation_id",
                Some(Value::Array(vec![Value::Integer(0u8.into()); 32])),
                "array generation",
            ),
            (
                "schema_generation_id",
                Some(Value::Text("a5".repeat(32))),
                "text generation",
            ),
            ("pending", None, "missing counter"),
            (
                "pending",
                Some(Value::Integer((-1i8).into())),
                "negative counter",
            ),
            (
                "pending",
                Some(Value::Tag(
                    2,
                    Box::new(Value::Bytes(vec![1, 0, 0, 0, 0, 0, 0, 0, 0])),
                )),
                "counter above uint64",
            ),
            (
                "replaced",
                Some(Value::Integer(u64::MAX.into())),
                "overflowing counter sum",
            ),
            (
                "state",
                Some(Value::Text("complete".into())),
                "complete with outstanding tickets",
            ),
        ] {
            let mut malformed = progress.clone();
            let entry = malformed
                .iter()
                .position(|(key, _)| key.as_text() == Some(field))
                .expect("progress field");
            if let Some(value) = value {
                malformed[entry].1 = value;
            } else {
                malformed.remove(entry);
            }
            fields[index].1 = Value::Map(malformed);
            assert!(decode(fields.clone()).is_err(), "{case}");
        }
    }

    #[test]
    fn memories_lifecycle_opcode() {
        use crate::envelope::request::act_as_of;
        use crate::envelope::response::{
            ErrorCategoryWire, ErrorCodeWire, ErrorResponse, ResponseBody,
        };
        use crate::ops::memory::*;
        use crate::receipt::ReceiptOutcome;
        use crate::RequestBody;

        const EOS: u8 = 0x80;
        let memory_id = 1 << 16;
        let selector = ActAs {
            namespace: "acme".into(),
            space: "acme:u1".into(),
            subject: String::new(),
            grant: 1 << 4,
        };
        let error_code = ErrorCodeWire::InvalidArgument;
        let error = ResponseBody::Error(ErrorResponse {
            code: error_code,
            category: ErrorCategoryWire::Validation,
            message: "memory not found".into(),
            details: None,
            retry_after_ms: None,
        });
        let cases = [
            (
                0x0035,
                0x00B5,
                RequestBody::MemoryHistory(MemoryHistoryRequest {
                    memory_id,
                    limit: 50,
                    cursor: vec![],
                    act_as: Some(selector.clone()),
                }),
                ResponseBody::MemoryHistory(MemoryHistoryResponse {
                    items: vec![],
                    next_cursor: vec![],
                    truncated_before: None,
                }),
            ),
            (
                0x0036,
                0x00B6,
                RequestBody::MemoryRelated(MemoryRelatedRequest {
                    memory_id,
                    limit: 5,
                    group: None,
                    cursor: vec![],
                    act_as: Some(selector.clone()),
                }),
                ResponseBody::MemoryRelated(MemoryRelatedResponse { groups: vec![] }),
            ),
            (
                0x0037,
                0x00B7,
                RequestBody::MemorySupersede(MemorySupersedeRequest {
                    memory_id,
                    text: "replacement".into(),
                    session_id: 0,
                    source_context: None,
                    act_as: Some(selector.clone()),
                }),
                ResponseBody::MemorySupersede(MemorySupersedeResponse {
                    memory_id: 2 << 16,
                    superseded_id: memory_id,
                    lsn: 1,
                    pending_stages: vec![],
                }),
            ),
            (
                0x0038,
                0x00B8,
                RequestBody::Restore(RestoreRequest {
                    memory_id,
                    act_as: Some(selector.clone()),
                }),
                ResponseBody::Restore(RestoreResponse {
                    memory_id,
                    outcome: RestoreOutcome::Restored,
                }),
            ),
            (
                0x0039,
                0x00B9,
                RequestBody::Reextract(ReextractRequest {
                    memory_id,
                    act_as: Some(selector.clone()),
                }),
                ResponseBody::Reextract(ReextractResponse {
                    memory_id,
                    outcome: ReextractOutcome::Queued,
                    write_lsn: 2,
                }),
            ),
        ];

        for (req, resp, request, response) in cases {
            let request_opcode = Opcode::from_u16(req).unwrap();
            assert_eq!(request.opcode(), request_opcode);
            assert_eq!(request.opcode().as_u16(), req);
            assert_eq!(act_as_of(&request), Some(&selector), "{request_opcode:?}");
            let decoded = RequestBody::decode(request_opcode, &request.encode()).unwrap();
            assert_eq!(decoded, request);
            assert_eq!(act_as_of(&decoded), Some(&selector));
            assert_eq!(response.opcode().as_u16(), resp);
            assert_eq!(response.opcode(), Opcode::from_u16(resp).unwrap());
            assert_eq!(request.is_read_only(), req <= 0x0036);

            let envelope = settlement_envelope(req);
            let mut payload = Vec::new();
            envelope.encode_into(&mut payload);
            let envelope_len = payload.len();
            response.encode_into(&mut payload);
            let wire = Frame::new(resp, EOS, 7, payload.clone()).encode();
            let (frame, tail) = Frame::decode(&wire).unwrap();
            assert!(tail.is_empty());
            assert_eq!(
                ResponseBody::decode_memory_lifecycle_response(&frame, request_opcode).unwrap(),
                (envelope, response)
            );

            let other_response = if resp == 0x00B8 { 0x00B9 } else { 0x00B8 };
            let mismatched = Frame::new(other_response, EOS, 7, payload.clone());
            assert!(matches!(
                ResponseBody::decode_memory_lifecycle_response(&mismatched, request_opcode),
                Err(ProtocolError::BadFrame(message)) if message.starts_with("expected reply opcode")
            ));

            let unassigned = Frame::new(0x0200, EOS, 7, payload);
            assert!(matches!(
                ResponseBody::decode_memory_lifecycle_response(&unassigned, request_opcode),
                Err(ProtocolError::UnknownOpcode(0x0200))
            ));

            let mut wrong_receipt = Vec::new();
            settlement_envelope(other_response - 0x80).encode_into(&mut wrong_receipt);
            wrong_receipt.extend_from_slice(&frame.payload[envelope_len..]);
            let mismatched = Frame::new(resp, EOS, 7, wrong_receipt);
            assert!(matches!(
                ResponseBody::decode_memory_lifecycle_response(&mismatched, request_opcode),
                Err(ProtocolError::BadFrame(message)) if message.starts_with("expected receipt opcode")
            ));

            let mut error_envelope = settlement_envelope(req);
            error_envelope.receipt.outcome = ReceiptOutcome::Refused {
                code: error_code as u16,
            };
            let mut error_payload = Vec::new();
            error_envelope.encode_into(&mut error_payload);
            let error_envelope_len = error_payload.len();
            error.encode_into(&mut error_payload);

            let wire = Frame::new(Opcode::Error.as_u16(), EOS, 7, error_payload).encode();
            let (frame, tail) = Frame::decode(&wire).unwrap();
            assert!(tail.is_empty());
            let (decoded, body) =
                ResponseBody::decode_memory_lifecycle_response(&frame, request_opcode).unwrap();
            assert_eq!(decoded, error_envelope);
            assert_eq!(body, error);

            error_envelope.receipt.op = other_response - 0x80;
            let mut wrong_receipt = Vec::new();
            error_envelope.encode_into(&mut wrong_receipt);
            wrong_receipt.extend_from_slice(&frame.payload[error_envelope_len..]);
            let mismatched = Frame::new(Opcode::Error.as_u16(), EOS, 7, wrong_receipt);
            assert!(matches!(
                ResponseBody::decode_memory_lifecycle_response(&mismatched, request_opcode),
                Err(ProtocolError::BadFrame(message)) if message.starts_with("expected receipt opcode")
            ));
        }
    }

    #[test]
    fn space_status_wire_contract() {
        use brain_core::nodes::assertion_derivation::SchemaGenerationId;

        use crate::ops::space_state::{SchemaRederivationState, SchemaRederivationStatus};
        use crate::{
            ActAs, LaggedEvent, LifecycleEvent, LifecycleFailureCause, LifecycleObligation,
            LifecycleStage, LifecycleState, Opcode, RequestBody, RequestEnvelope, ResponseBody,
            ResponseEnvelope, SpaceStatusFailure, SpaceStatusRequest, SpaceStatusResponse,
            SubscriptionCursor, SubscriptionEvent, SubscriptionJournalEvent,
        };

        const STREAM: u32 = 7;
        const EOS: u8 = 0x80;
        const BIG: u64 = (1 << 53) + 1;

        for (golden, act_as) in [
            (REQ_SPACE_STATUS_IMPLICIT, None),
            (
                REQ_SPACE_STATUS_ACT_AS,
                Some(ActAs {
                    namespace: "tenant".into(),
                    space: "notes".into(),
                    subject: "reader".into(),
                    grant: 2,
                }),
            ),
        ] {
            let request = RequestBody::SpaceStatus(SpaceStatusRequest { act_as });
            let envelope = RequestEnvelope::default();
            let mut payload = Vec::new();
            envelope
                .encode_into(&mut payload)
                .expect("request envelope");
            request.encode_into(&mut payload);
            let wire = wire_bytes(golden);
            assert_eq!(
                Frame::new(request.opcode().as_u16(), EOS, STREAM, payload).encode(),
                wire
            );
            let (frame, tail) = Frame::decode(&wire).expect("status request frame");
            assert!(tail.is_empty());
            assert_eq!(frame.header.opcode_u16(), 0x0060);
            let (metadata, body) =
                RequestEnvelope::decode_prefix(&frame.payload).expect("status request metadata");
            assert_eq!(metadata, envelope);
            assert_eq!(
                RequestBody::decode(
                    Opcode::from_u16(0x0060).expect("status request opcode"),
                    body
                )
                .expect("status request body"),
                request
            );
        }

        let empty = SpaceStatusResponse {
            accepted_write_lsn: 0,
            settled_through_lsn: 0,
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
            schema_rederivation: SchemaRederivationStatus::idle(SchemaGenerationId::from_bytes(
                [0x32; 32],
            )),
            embedding_pending: 0,
            processing_lag: 0,
            processing_lag_budget: 0,
        };
        let populated = SpaceStatusResponse {
            accepted_write_lsn: u64::MAX,
            settled_through_lsn: BIG - 1,
            settled: false,
            quiescent: false,
            extraction_pending: 23,
            entity_resolution_pending: 24,
            statement_indexing_pending: 255,
            lexical_publication_pending: 256,
            statement_vectors_queued: 65_535,
            statement_vectors_in_flight: 65_536,
            links_pending: 65_537,
            auto_edges_pending: 1 << 32,
            temporal_edges_pending: BIG,
            consolidation_pending: u64::MAX,
            failed_writes: 2,
            open_references: u64::MAX,
            ambiguous_references: 1 << 32,
            unkeyed_references: 65_536,
            refused_facts: 24,
            first_failure: Some(SpaceStatusFailure {
                write_lsn: BIG,
                member: u32::MAX,
                stage: LifecycleStage::StatementVectors,
                cause: LifecycleFailureCause::RetryExhausted,
                at_unix_nanos: None,
                memory_id: None,
            }),
            latest_failure: Some(SpaceStatusFailure {
                write_lsn: u64::MAX,
                member: 24,
                stage: LifecycleStage::LexicalPublication,
                cause: LifecycleFailureCause::PublicationFailed,
                at_unix_nanos: None,
                memory_id: None,
            }),
            schema_rederivation: SchemaRederivationStatus::new(
                SchemaGenerationId::from_bytes([0xa5; 32]),
                true,
                u64::MAX,
                65_536,
                24,
                BIG,
                1,
            )
            .expect("running rebuild with pending tickets and a terminal failure"),
            embedding_pending: 22,
            processing_lag: BIG,
            processing_lag_budget: 1_000_000,
        };
        let status_opcode = Opcode::from_u16(0x00e0).expect("status response opcode");
        check_malformed_schema_status(status_opcode, &populated);
        for (failed, state) in [
            (0, SchemaRederivationState::Complete),
            (1, SchemaRederivationState::Failed),
        ] {
            let schema_rederivation = SchemaRederivationStatus::new(
                populated.schema_rederivation.schema_generation_id(),
                true,
                failed,
                0,
                0,
                0,
                failed,
            )
            .expect("drained rebuild");
            let expected = SpaceStatusResponse {
                schema_rederivation,
                ..empty.clone()
            };
            let body = crate::cbor::to_cbor_bytes(&expected);
            let ResponseBody::SpaceStatus(decoded) =
                ResponseBody::decode(status_opcode, &body).expect("terminal status body")
            else {
                panic!("expected status response");
            };
            assert_eq!(decoded.schema_rederivation.state(), state);
            assert_eq!(decoded, expected);
        }

        for (golden, status) in [
            (RESP_SPACE_STATUS_EMPTY, empty),
            (RESP_SPACE_STATUS_BOUNDARIES, populated),
        ] {
            let response = ResponseBody::SpaceStatus(status);
            let envelope = settlement_envelope(0x0060);
            let mut payload = Vec::new();
            envelope.encode_into(&mut payload);
            response.encode_into(&mut payload);
            let mut wire = wire_bytes(golden);
            assert_eq!(
                Frame::new(response.opcode().as_u16(), EOS, STREAM, payload).encode(),
                wire
            );

            let (frame, tail) = Frame::decode(&wire).expect("status response frame");
            assert!(tail.is_empty());
            assert_eq!(frame.header.opcode_u16(), 0x00e0);
            let (metadata, body) =
                ResponseEnvelope::decode_prefix(&frame.payload).expect("status response metadata");
            assert_eq!(metadata, envelope);
            assert_eq!(
                ResponseBody::decode(status_opcode, body).expect("status response body"),
                response
            );
            assert!(
                ResponseBody::decode(status_opcode, &frame.payload).is_err(),
                "body decoder refuses an envelope prefix"
            );
            assert!(
                ResponseEnvelope::decode_prefix(body).is_err(),
                "bare status has no response metadata"
            );
            assert!(
                ResponseBody::decode(status_opcode, &body[..body.len() - 1]).is_err(),
                "truncated status body"
            );
            let mut trailing = body.to_vec();
            trailing.push(0xa0);
            assert!(
                ResponseBody::decode(status_opcode, &trailing).is_err(),
                "trailing CBOR map"
            );

            let (mut fields, _): (ciborium::Value, _) =
                crate::cbor::from_cbor_prefix(body).expect("status CBOR map");
            fields.as_map_mut().expect("status fields")[0].1 = ciborium::Value::Text("0".into());
            let mut malformed = Vec::new();
            crate::cbor::write_cbor(&fields, &mut malformed);
            assert!(
                ResponseBody::decode(status_opcode, &malformed).is_err(),
                "text LSN"
            );

            wire[HEADER_SIZE] ^= 1;
            assert!(matches!(
                Frame::decode(&wire),
                Err(ProtocolError::BadPayloadCrc)
            ));
        }

        let cursor = |position| SubscriptionCursor {
            generation: [0x11; 16],
            position,
        };
        let lifecycle = |position, state| {
            SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                cursor: cursor(position),
                memory_id: Some(u128::MAX - 1),
                write_lsn: BIG,
                member: u32::MAX,
                attempt: 1,
                state,
            })
        };
        let obligation = LifecycleObligation {
            stage: LifecycleStage::Extraction,
            item: [0x22; 16],
            token: u64::MAX,
        };
        let events = [
            (SUBSCRIBE_ACCEPTED, lifecycle(BIG, LifecycleState::Accepted)),
            (
                SUBSCRIBE_STARTED,
                lifecycle(BIG + 1, LifecycleState::Started { obligation }),
            ),
            (
                SUBSCRIBE_COMPLETED,
                lifecycle(
                    BIG + 2,
                    LifecycleState::Completed {
                        obligation,
                        count: BIG,
                        extracted: None,
                    },
                ),
            ),
            (
                SUBSCRIBE_LAGGED,
                SubscriptionJournalEvent::Lagged(LaggedEvent {
                    cursor: cursor(BIG + 4),
                    first_missed: BIG + 3,
                    last_missed: BIG + 4,
                }),
            ),
            (
                SUBSCRIBE_SETTLED,
                lifecycle(BIG + 5, LifecycleState::Settled),
            ),
        ];
        let subscribe_opcode = Opcode::from_u16(0x00b0).expect("subscription opcode");
        let envelope = settlement_envelope(0x0030);
        let mut opening = Vec::new();
        envelope.encode_into(&mut opening);
        let mut actual = Frame::new(subscribe_opcode.as_u16(), 0, STREAM, opening).encode();
        let mut golden = wire_bytes(SUBSCRIBE_OPEN);
        for (wire, event) in events {
            let body = ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(event));
            actual.extend(Frame::new(body.opcode().as_u16(), 0, STREAM, body.encode()).encode());
            golden.extend(wire_bytes(wire));
        }
        actual.extend(Frame::new(subscribe_opcode.as_u16(), EOS, STREAM, Vec::new()).encode());
        golden.extend(wire_bytes(SUBSCRIBE_EOS));
        assert_eq!(actual, golden);

        let (opening, mut rest) = Frame::decode(&golden).expect("subscription opening frame");
        let (metadata, body) = ResponseEnvelope::decode_prefix(&opening.payload)
            .expect("subscription opening metadata");
        assert_eq!(metadata, envelope);
        assert!(body.is_empty());
        assert!(ResponseBody::decode(subscribe_opcode, &opening.payload).is_err());
        for (_, event) in events {
            let (frame, tail) = Frame::decode(rest).expect("subscription event frame");
            rest = tail;
            assert!(ResponseEnvelope::decode_prefix(&frame.payload).is_err());
            assert_eq!(
                ResponseBody::decode(subscribe_opcode, &frame.payload)
                    .expect("bare subscription event"),
                ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(event))
            );
        }
        let (eos, rest) = Frame::decode(rest).expect("subscription EOS frame");
        assert_eq!(eos.header.flags_u8(), EOS);
        assert!(eos.payload.is_empty());
        assert!(rest.is_empty());
    }

    #[test]
    fn memories_lifecycle_event_skipped_roundtrip() {
        use crate::{
            LifecycleEvent, LifecycleObligation, LifecycleStage, LifecycleState, ResponseBody,
            SubscriptionCursor, SubscriptionEvent, SubscriptionJournalEvent,
        };

        let obligation = LifecycleObligation {
            stage: LifecycleStage::Extraction,
            item: [0x22; 16],
            token: u64::MAX,
        };
        let skipped = LifecycleState::Skipped { obligation };
        assert_eq!(
            serde_json::to_value(skipped).expect("serialize skipped lifecycle state"),
            serde_json::json!({ "state": "skipped", "obligation": obligation })
        );

        let roundtrip = |state| {
            let body = ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(
                SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                    cursor: SubscriptionCursor {
                        generation: [0x11; 16],
                        position: (1 << 53) + 1,
                    },
                    memory_id: Some(u128::MAX - 1),
                    write_lsn: (1 << 53) + 2,
                    member: 0,
                    attempt: 1,
                    state,
                }),
            ));
            let opcode = body.opcode();
            let wire = Frame::new(opcode.as_u16(), 0, 7, body.encode()).encode();
            let (frame, rest) = Frame::decode(&wire).expect("decode subscription event frame");
            assert!(rest.is_empty());
            assert_eq!(
                ResponseBody::decode(opcode, &frame.payload).expect("decode subscription event"),
                body
            );
            wire
        };
        assert_ne!(
            roundtrip(skipped),
            roundtrip(LifecycleState::Completed {
                obligation,
                count: 0,
                extracted: None,
            })
        );
    }

    #[test]
    fn a_halted_write_names_its_failure_across_the_wire() {
        use crate::{
            LifecycleEvent, LifecycleFailureCause, LifecycleStage, LifecycleState, ResponseBody,
            SubscriptionCursor, SubscriptionEvent, SubscriptionJournalEvent,
        };

        let halted = LifecycleState::Halted {
            stage: LifecycleStage::StatementVectors,
            cause: LifecycleFailureCause::RetryExhausted,
        };
        let failed = LifecycleState::Failed {
            stage: LifecycleStage::StatementVectors,
            cause: LifecycleFailureCause::RetryExhausted,
        };
        let json = serde_json::to_value(halted).expect("serialize halted state");
        assert_eq!(json["state"], "halted");
        assert_eq!(
            serde_json::to_value(failed).expect("serialize failed state")["state"],
            "failed"
        );
        let body = |state| {
            ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(
                SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                    cursor: SubscriptionCursor {
                        generation: [0x11; 16],
                        position: 9,
                    },
                    memory_id: Some(7),
                    write_lsn: 3,
                    member: 0,
                    attempt: 2,
                    state,
                }),
            ))
        };
        let halted_body = body(halted);
        let opcode = halted_body.opcode();
        let wire = Frame::new(opcode.as_u16(), 0, 7, halted_body.encode()).encode();
        let (frame, rest) = Frame::decode(&wire).expect("decode halted event frame");
        assert!(rest.is_empty());
        let decoded = ResponseBody::decode(opcode, &frame.payload).expect("decode halted event");
        assert_eq!(decoded, halted_body);
        assert_ne!(decoded, body(failed));
    }

    #[test]
    fn an_extraction_completion_carries_its_yield_across_the_wire() {
        use crate::{
            DerivationUsage, ExtractionYield, LifecycleEvent, LifecycleObligation, LifecycleStage,
            LifecycleState, ResponseBody, SubscriptionCursor, SubscriptionEvent,
            SubscriptionJournalEvent,
        };

        let state = LifecycleState::Completed {
            obligation: LifecycleObligation {
                stage: LifecycleStage::Extraction,
                item: [0x33; 16],
                token: 9,
            },
            count: 1,
            extracted: Some(ExtractionYield {
                entities: 5,
                statements: 3,
                relations: 2,
                dropped: 1,
                usage: Some(DerivationUsage {
                    prompt_tokens: 1200,
                    cached_tokens: 800,
                    completion_tokens: 90,
                    reasoning_tokens: 0,
                }),
            }),
        };
        let body = ResponseBody::SubscribeEvent(SubscriptionEvent::from_journal(
            SubscriptionJournalEvent::Lifecycle(LifecycleEvent {
                cursor: SubscriptionCursor {
                    generation: [0x11; 16],
                    position: 4,
                },
                memory_id: Some(7),
                write_lsn: 3,
                member: 0,
                attempt: 1,
                state,
            }),
        ));
        let opcode = body.opcode();
        assert_eq!(
            ResponseBody::decode(opcode, &body.encode()).expect("decode subscription event"),
            body
        );
        assert_eq!(
            serde_json::to_value(state).expect("serialize completed state")["extracted"]
                ["statements"],
            3
        );
    }

    fn sample_frame() -> Frame {
        Frame::new(0x0021, 0, 7, b"hello brain".to_vec())
    }

    #[test]
    fn try_new_accepts_a_payload_at_the_cap() {
        // This intentionally allocates about 16 MiB to exercise the wire cap.
        let frame = Frame::try_new(0x0021, 0, 7, vec![0u8; MAX_PAYLOAD_BYTES])
            .expect("payload at the cap is valid");
        assert_eq!(frame.payload.len(), MAX_PAYLOAD_BYTES);
    }

    #[test]
    fn try_new_rejects_a_payload_over_the_cap_so_the_abort_door_is_shut() {
        // This intentionally allocates about 16 MiB to exercise the wire cap.
        // Release builds abort on panic, so the oversize result must be returned.
        let result = Frame::try_new(0x0021, 0, 7, vec![0u8; MAX_PAYLOAD_BYTES + 1]);
        assert!(matches!(
            result,
            Err(ProtocolError::OversizePayload {
                max,
                ..
            }) if max == MAX_PAYLOAD_BYTES as u32
        ));
    }

    #[test]
    fn encode_then_decode_roundtrip() {
        let original = sample_frame();
        let bytes = original.encode();
        assert_eq!(bytes.len(), HEADER_SIZE + original.payload.len());

        let (decoded, rest) = Frame::decode(&bytes).expect("decode round-trip");
        assert!(rest.is_empty(), "decoder consumed exactly one frame");
        assert_eq!(decoded.payload, original.payload);
        assert_eq!(decoded.header.opcode_u16(), original.header.opcode_u16());
        assert_eq!(decoded.header.stream_id_u32(), 7);
        assert_eq!(
            decoded.header.payload_len_u32() as usize,
            original.payload.len()
        );
    }

    #[test]
    fn encode_then_decode_empty_payload() {
        let frame = Frame::new(0x0010, 0, 0, Vec::new());
        let bytes = frame.encode();
        assert_eq!(bytes.len(), HEADER_SIZE);
        let (decoded, rest) = Frame::decode(&bytes).expect("decode empty");
        assert!(rest.is_empty());
        assert!(decoded.payload.is_empty());
        // payload_crc32c MUST be zero when payload_len is zero.
        assert_eq!(decoded.header.payload_crc32c, [0; 4]);
    }

    #[test]
    fn decode_returns_unconsumed_tail() {
        let mut bytes = sample_frame().encode();
        bytes.extend_from_slice(b"AFTERBYTES");
        let (_frame, rest) = Frame::decode(&bytes).expect("decode with trailing bytes");
        assert_eq!(rest, b"AFTERBYTES");
    }

    #[test]
    fn decode_rejects_bad_magic() {
        let mut bytes = sample_frame().encode();
        bytes[0] = b'X';
        assert!(matches!(
            Frame::decode(&bytes),
            Err(ProtocolError::BadMagic)
        ));
        // Sanity: the unmodified bytes started with MAGIC.
        assert_ne!(MAGIC[0], b'X');
    }

    #[test]
    fn decode_rejects_bad_header_crc() {
        let mut bytes = sample_frame().encode();
        // Flip a bit inside the header CRC field (offsets 7..11).
        bytes[7] ^= 0xFF;
        assert!(matches!(
            Frame::decode(&bytes),
            Err(ProtocolError::BadHeaderCrc)
        ));
    }

    #[test]
    fn decode_rejects_bad_payload_crc() {
        let mut bytes = sample_frame().encode();
        // Flip a payload byte (after the 31-byte header) without touching
        // any header field; the header CRC remains valid.
        bytes[HEADER_SIZE] ^= 0xFF;
        assert!(matches!(
            Frame::decode(&bytes),
            Err(ProtocolError::BadPayloadCrc)
        ));
    }

    #[test]
    fn decode_rejects_truncated_header() {
        let bytes = sample_frame().encode();
        let truncated = &bytes[..HEADER_SIZE - 1];
        assert!(matches!(
            Frame::decode(truncated),
            Err(ProtocolError::Truncated {
                have,
                need: HEADER_SIZE
            }) if have == HEADER_SIZE - 1
        ));
    }

    #[test]
    fn decode_rejects_truncated_payload() {
        let bytes = sample_frame().encode();
        // Drop the last 5 bytes of the payload — header passes, payload
        // bound check fails.
        let truncated = &bytes[..bytes.len() - 5];
        let result = Frame::decode(truncated);
        assert!(matches!(result, Err(ProtocolError::Truncated { .. })));
    }

    #[test]
    fn decode_rejects_oversize_payload() {
        // A 100-byte payload is fine for the spec max but exceeds a smaller
        // negotiated limit of 50 bytes — decode_with_max rejects it before
        // touching the buffer.
        let big = Frame::new(0x0021, 0, 1, vec![0xAB; 100]);
        let bytes = big.encode();
        let result = Frame::decode_with_max(&bytes, 50);
        assert!(matches!(
            result,
            Err(ProtocolError::OversizePayload { len: 100, max: 50 })
        ));
    }

    #[test]
    fn encode_seals_against_caller_drift() {
        // Build a frame, then mutate the payload after construction. The
        // CRC fields stored in `frame.header` are now stale, but `encode`
        // recomputes them — the resulting bytes round-trip cleanly.
        let mut frame = sample_frame();
        frame.payload.extend_from_slice(b"!!! more text");
        let bytes = frame.encode();
        let (decoded, _) = Frame::decode(&bytes).expect("encode reseals stale CRCs");
        assert_eq!(decoded.payload, frame.payload);
    }

    proptest! {
        /// Round-trip property: any well-formed `Frame::new(...).encode()`
        /// must decode back to a frame with the same opcode, flags, stream
        /// id, and payload. Payloads bounded at 8 KiB to keep test runtime
        /// reasonable (spec hard cap is 16 MiB - 1).
        #[test]
        fn encode_decode_round_trip(
            opcode in any::<u16>(),
            // Reserved bits MUST be zero; restrict to the defined-flags mask.
            flags in prop::sample::select(vec![
                0u8, 0x80, 0x40, 0x20, 0xC0, 0xA0, 0x60, 0xE0,
            ]),
            stream_id in any::<u32>(),
            payload in vec(any::<u8>(), 0..=8192usize),
        ) {
            let original = Frame::new(opcode, flags, stream_id, payload.clone());
            let bytes = original.encode();
            let (decoded, rest) = Frame::decode(&bytes)
                .expect("Frame::new+encode must always produce a decodable frame");
            prop_assert!(rest.is_empty());
            prop_assert_eq!(decoded.header.opcode_u16(), opcode);
            prop_assert_eq!(decoded.header.flags_u8(), flags);
            prop_assert_eq!(decoded.header.stream_id_u32(), stream_id);
            prop_assert_eq!(decoded.header.payload_len_u32() as usize, payload.len());
            prop_assert_eq!(decoded.payload, payload);
        }

        /// Robustness property: `Frame::decode` MUST NOT panic on arbitrary
        /// input. It either returns a structured `ProtocolError`, or
        /// succeeds — and if it succeeds, the consumed prefix must
        /// re-encode to itself (the decoder accepted only canonical bytes).
        ///
        /// validation is layered and deterministic — so an
        /// adversary feeding garbage cannot cause UB or panics.
        #[test]
        fn decode_arbitrary_bytes_is_total(
            bytes in vec(any::<u8>(), 0..=8192usize),
        ) {
            match Frame::decode(&bytes) {
                Ok((frame, rest)) => {
                    let consumed = bytes.len() - rest.len();
                    let reencoded = frame.encode();
                    prop_assert_eq!(reencoded.as_slice(), &bytes[..consumed]);
                }
                Err(_) => {
                    // Any structured error variant is acceptable; the
                    // contract is just "no panic, return a Result".
                }
            }
        }
    }
}
