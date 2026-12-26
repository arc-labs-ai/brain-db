//! Metadata prefixes for operation payloads.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::cbor::{from_cbor_prefix, write_cbor};
use crate::ops::memory::ClientRequestId;
use crate::receipt::Receipt;
use crate::{Opcode, ProtocolError};

/// Returns whether the opcode starts an operation payload with an envelope.
/// For ERROR, this applies on operation streams. A connection-level ERROR
/// and subsequent frames of an operation stream have no metadata prefix.
#[must_use]
pub fn carries_envelope(opcode: Opcode) -> bool {
    !opcode.is_connection_level()
        && !matches!(opcode, Opcode::CancelStream | Opcode::CancelStreamAck)
}

/// Brain-assigned operation identity, packed as boot, shard and sequence.
/// On the wire it is a 16-byte CBOR byte string, big-endian.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ServerRequestId(pub u128);

impl Serialize for ServerRequestId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        RequestIdBytes::from(*self).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ServerRequestId {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        RequestIdBytes::deserialize(deserializer).map(Self::from)
    }
}

#[derive(Serialize, Deserialize)]
struct RequestIdBytes(#[serde(with = "crate::cbor::byte_array16")] [u8; 16]);

impl From<RequestIdBytes> for ServerRequestId {
    fn from(bytes: RequestIdBytes) -> Self {
        Self(u128::from_be_bytes(bytes.0))
    }
}

impl From<ServerRequestId> for RequestIdBytes {
    fn from(id: ServerRequestId) -> Self {
        Self(id.0.to_be_bytes())
    }
}

impl ServerRequestId {
    #[must_use]
    pub const fn shard(self) -> u16 {
        let bytes = self.0.to_be_bytes();
        u16::from_be_bytes([bytes[4], bytes[5]])
    }
}

impl fmt::Display for ServerRequestId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:032x}", self.0)
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RequestEnvelope {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "decode_trace"
    )]
    pub trace_context: Option<TraceContext>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_strict_byte_array16"
    )]
    pub idempotency_key: Option<[u8; 16]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_request_id: Option<ClientRequestId>,
    /// Milliseconds the client waits for the answer, from when it sent the
    /// request. The request's deadline when present; zero is malformed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<std::num::NonZeroU32>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct TraceContext {
    #[serde(with = "traceparent_text")]
    pub traceparent: [u8; 55],
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "decode_tracestate"
    )]
    pub tracestate: Option<String>,
}

impl TraceContext {
    /// Returns the trace id, parent span id and sampled flag for a valid
    /// version-00 parent. A malformed context never prevents dispatch.
    #[must_use]
    pub fn parent(&self) -> Option<([u8; 16], [u8; 8], bool)> {
        let bytes = &self.traceparent;
        if &bytes[..3] != b"00-"
            || bytes[35] != b'-'
            || bytes[52] != b'-'
            || self
                .tracestate
                .as_ref()
                .is_some_and(|state| state.len() > 512)
        {
            return None;
        }

        let trace_id = decode_hex(&bytes[3..35])?;
        let span_id = decode_hex(&bytes[36..52])?;
        let [flags] = decode_hex(&bytes[53..])?;
        if trace_id == [0; 16] || span_id == [0; 8] {
            return None;
        }
        Some((trace_id, span_id, flags & 1 != 0))
    }
}

fn decode_hex<const N: usize>(bytes: &[u8]) -> Option<[u8; N]> {
    fn digit(byte: u8) -> Option<u8> {
        match byte {
            b'0'..=b'9' => Some(byte - b'0'),
            b'a'..=b'f' => Some(byte - b'a' + 10),
            _ => None,
        }
    }

    let (pairs, tail) = bytes.as_chunks::<2>();
    if pairs.len() != N || !tail.is_empty() {
        return None;
    }
    let mut output = [0; N];
    for (slot, &[high, low]) in output.iter_mut().zip(pairs) {
        *slot = (digit(high)? << 4) | digit(low)?;
    }
    Some(output)
}

// A present malformed context is represented by an invalid parent so the
// admission layer can distinguish it from an omitted context and count it.
fn decode_trace<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<TraceContext>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Context {
        Parsed(TraceContext),
        Malformed(serde::de::IgnoredAny),
    }
    Ok(Some(match Context::deserialize(deserializer)? {
        Context::Parsed(context) => context,
        Context::Malformed(_) => TraceContext {
            traceparent: [0; 55],
            tracestate: None,
        },
    }))
}

fn decode_tracestate<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<String>, D::Error> {
    let state = String::deserialize(deserializer)?;
    if state.len() > 512 {
        return Err(serde::de::Error::custom("tracestate exceeds 512 bytes"));
    }
    Ok(Some(state))
}

mod traceparent_text {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8; 55], serializer: S) -> Result<S::Ok, S::Error> {
        let text = std::str::from_utf8(bytes).map_err(serde::ser::Error::custom)?;
        if !text.is_ascii() {
            return Err(serde::ser::Error::custom("traceparent must be ASCII"));
        }
        serializer.serialize_str(text)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 55], D::Error> {
        let text = String::deserialize(deserializer)?;
        if !text.is_ascii() {
            return Err(serde::de::Error::custom("traceparent must be ASCII"));
        }
        text.as_bytes()
            .try_into()
            .map_err(|_| serde::de::Error::invalid_length(text.len(), &"55 ASCII bytes"))
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResponseEnvelope {
    pub server_request_id: ServerRequestId,
    pub receipt: Receipt,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "crate::cbor::opt_strict_byte_array16"
    )]
    pub trace_id: Option<[u8; 16]>,
}

impl RequestEnvelope {
    /// How long the client waits for the answer, when it said.
    #[must_use]
    pub fn client_timeout(&self) -> Option<std::time::Duration> {
        self.timeout_ms
            .map(|ms| std::time::Duration::from_millis(u64::from(ms.get())))
    }

    /// Append the metadata map before writing the body's CBOR.
    pub fn encode_into(&self, buffer: &mut Vec<u8>) -> Result<(), ProtocolError> {
        if self
            .trace_context
            .as_ref()
            .is_some_and(|context| context.parent().is_none())
        {
            return Err(ProtocolError::MalformedPayload(
                "invalid outgoing trace context".into(),
            ));
        }
        write_cbor(self, buffer);
        Ok(())
    }

    /// Decode the metadata prefix and leave the body and any raw tail intact.
    pub fn decode_prefix(payload: &[u8]) -> Result<(Self, &[u8]), ProtocolError> {
        let (envelope, consumed) = from_cbor_prefix(payload)?;
        Ok((envelope, &payload[consumed..]))
    }
}

impl ResponseEnvelope {
    /// Append the metadata map before writing the body's CBOR.
    pub fn encode_into(&self, buffer: &mut Vec<u8>) {
        write_cbor(self, buffer);
    }

    /// Decode the metadata prefix and leave the response body intact.
    pub fn decode_prefix(payload: &[u8]) -> Result<(Self, &[u8]), ProtocolError> {
        let (envelope, consumed) = from_cbor_prefix(payload)?;
        Ok((envelope, &payload[consumed..]))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn a_client_timeout_round_trips_and_zero_is_malformed() {
        let envelope = RequestEnvelope {
            timeout_ms: std::num::NonZeroU32::new(1_500),
            ..RequestEnvelope::default()
        };
        let mut payload = Vec::new();
        envelope.encode_into(&mut payload).unwrap();
        let (decoded, tail) = RequestEnvelope::decode_prefix(&payload).unwrap();
        assert!(tail.is_empty());
        assert_eq!(
            decoded.client_timeout(),
            Some(std::time::Duration::from_millis(1_500))
        );
        assert_eq!(RequestEnvelope::default().client_timeout(), None);

        let mut zero = Vec::new();
        write_cbor(&BTreeMap::from([("timeout_ms", 0u32)]), &mut zero);
        assert!(RequestEnvelope::decode_prefix(&zero).is_err());
    }

    #[test]
    fn memories_envelope_client_request_id() {
        let boundary = "é".repeat(64);
        let body = [0xa0];
        for client_request_id in [
            None,
            Some(ClientRequestId::try_from(boundary.clone()).unwrap()),
        ] {
            let envelope = RequestEnvelope {
                client_request_id,
                ..RequestEnvelope::default()
            };
            let mut payload = Vec::new();
            envelope.encode_into(&mut payload).unwrap();
            if envelope.client_request_id.is_none() {
                assert_eq!(payload, [0xa0]);
            }
            payload.extend_from_slice(&body);
            let (decoded, tail) = RequestEnvelope::decode_prefix(&payload).unwrap();
            assert_eq!(decoded, envelope);
            assert_eq!(tail, body);
        }

        for invalid in [String::new(), format!("{boundary}x")] {
            let mut payload = Vec::new();
            write_cbor(
                &BTreeMap::from([("client_request_id", &invalid)]),
                &mut payload,
            );
            assert!(matches!(
                RequestEnvelope::decode_prefix(&payload),
                Err(ProtocolError::MalformedPayload(_))
            ));
        }
    }
}
