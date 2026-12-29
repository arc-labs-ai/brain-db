//! CBOR encode/decode helpers for request and response bodies.
//!
//! An operation payload starts with a CBOR metadata map followed by the
//! structured body's CBOR and, for direct vector encode, a trailing raw
//! little-endian `f32` section. Vectors
//! never enter the CBOR — keeping per-float tagging out of the encoding
//! and the bytes contiguous for bulk copy. CBOR is RFC 8949; any
//! language reads a payload with a stock decoder, which is what lets
//! Brain ship no client library.
//!
//! Encoding is reproducible-deterministic: a given value always encodes
//! to the same bytes (fixed struct field order, shortest-form integers
//! from `ciborium`), which is what the conformance corpus pins.
//!
//! Before deserializing a body, decoding returns `MalformedPayload` for
//! byte-string map keys, indefinite strings with indefinite or mismatched
//! major-type chunks, reserved head forms, and nesting past 256 levels.
//! Tags do not count toward nesting.

use serde::de::DeserializeOwned;
use serde::Serialize;

use crate::error::ProtocolError;

/// Serialize a value into a freshly allocated CBOR byte vector. The only
/// failure mode for an owned in-memory value is allocation, so the
/// unreachable error path is unwrapped with a descriptive message.
pub fn to_cbor_bytes<T: Serialize>(value: &T) -> Vec<u8> {
    let mut buf = Vec::new();
    write_cbor(value, &mut buf);
    buf
}

/// Append one CBOR value to an existing payload buffer.
pub fn write_cbor<T: Serialize>(value: &T, buffer: &mut Vec<u8>) {
    ciborium::into_writer(value, buffer)
        .expect("invariant: CBOR encode of an owned value is infallible");
}

/// Decode a CBOR `T` from `bytes`, requiring that the whole buffer is
/// consumed. Trailing bytes after a complete CBOR item mean a malformed
/// frame (non-vector payloads have no trailing section). Any decode
/// error maps to [`ProtocolError::MalformedPayload`]. Before deserialization,
/// the decoder refuses byte-string map keys, indefinite strings with
/// indefinite or mismatched major-type chunks, reserved head forms, and
/// nesting past 256 levels. Tags do not count toward nesting.
pub fn from_cbor_bytes<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, ProtocolError> {
    let item = cbor_item_prefix(bytes)?;
    if item.len() != bytes.len() {
        return Err(ProtocolError::MalformedPayload(
            "trailing bytes after CBOR payload".into(),
        ));
    }
    decode_item(item)
}

/// Decode a CBOR `T` from the front of `bytes` and return how many bytes
/// the CBOR section consumed, so the caller can read a trailing raw
/// section (e.g. an embedding vector) from `bytes[consumed..]`.
/// Before deserialization, the decoder returns
/// [`ProtocolError::MalformedPayload`] for byte-string map keys, indefinite
/// strings with indefinite or mismatched major-type chunks, reserved head
/// forms, and nesting past 256 levels. Tags do not count toward nesting.
pub fn from_cbor_prefix<T: DeserializeOwned>(bytes: &[u8]) -> Result<(T, usize), ProtocolError> {
    let item = cbor_item_prefix(bytes)?;
    Ok((decode_item(item)?, item.len()))
}

fn decode_item<T: DeserializeOwned>(mut item: &[u8]) -> Result<T, ProtocolError> {
    let value = ciborium::from_reader(&mut item)
        .map_err(|e| ProtocolError::MalformedPayload(format!("CBOR decode failed: {e}")))?;
    if !item.is_empty() {
        return Err(ProtocolError::MalformedPayload(
            "unconsumed bytes inside CBOR item".into(),
        ));
    }
    Ok(value)
}

fn cbor_item_prefix(bytes: &[u8]) -> Result<&[u8], ProtocolError> {
    const MAX_DEPTH: usize = 256;
    let mut input = bytes;
    walk_item(&mut input, MAX_DEPTH, ItemRole::Value)
        .map_err(|reason| ProtocolError::MalformedPayload(reason.into()))?;
    Ok(&bytes[..bytes.len() - input.len()])
}

enum ItemRole {
    MapKey,
    Value,
}

fn walk_item(input: &mut &[u8], depth: usize, role: ItemRole) -> Result<(), &'static str> {
    if depth == 0 {
        return Err("CBOR nesting limit exceeded");
    }
    let (major, argument) = loop {
        match read_head(input)? {
            (6, Some(_)) => continue,
            head => break head,
        }
    };
    if major == 2 && matches!(role, ItemRole::MapKey) {
        return Err("CBOR map key cannot be a byte string");
    }
    match (major, argument) {
        (0 | 1 | 7, Some(_)) => Ok(()),
        (2 | 3, Some(len)) => skip_string(input, len),
        (2 | 3, None) => {
            while !consume_break(input) {
                let (chunk_major, len) = read_head(input)?;
                let len = len
                    .filter(|_| chunk_major == major)
                    .ok_or("indefinite CBOR string requires definite chunks of the same type")?;
                skip_string(input, len)?;
            }
            Ok(())
        }
        (4 | 5, count) => {
            let mut remaining = count;
            loop {
                match remaining {
                    Some(0) => break,
                    Some(n) => remaining = Some(n - 1),
                    None if consume_break(input) => break,
                    None => {}
                }
                if major == 5 {
                    walk_item(input, depth - 1, ItemRole::MapKey)?;
                }
                walk_item(input, depth - 1, ItemRole::Value)?;
            }
            Ok(())
        }
        _ => Err("invalid indefinite CBOR item"),
    }
}

fn read_head(input: &mut &[u8]) -> Result<(u8, Option<u64>), &'static str> {
    let (&head, rest) = input.split_first().ok_or("truncated CBOR item")?;
    *input = rest;
    let argument = match head & 31 {
        n @ 0..=23 => Some(u64::from(n)),
        n @ 24..=27 => {
            let width = 1 << (n - 24);
            let (argument, rest) = input.split_at_checked(width).ok_or("truncated CBOR head")?;
            *input = rest;
            let mut bytes = [0; 8];
            bytes[8 - width..].copy_from_slice(argument);
            Some(u64::from_be_bytes(bytes))
        }
        31 => None,
        _ => return Err("reserved CBOR additional information"),
    };
    Ok((head >> 5, argument))
}

fn skip_string(input: &mut &[u8], len: u64) -> Result<(), &'static str> {
    let len = usize::try_from(len).map_err(|_| "CBOR string length out of range")?;
    *input = input.get(len..).ok_or("truncated CBOR string")?;
    Ok(())
}

fn consume_break(input: &mut &[u8]) -> bool {
    if let Some((&0xff, rest)) = input.split_first() {
        *input = rest;
        return true;
    }
    false
}

/// Pack an `f32` slice into a contiguous little-endian byte vector for
/// the trailing raw-vector section.
pub fn append_f32_le(values: &[f32], buffer: &mut Vec<u8>) {
    buffer.reserve(std::mem::size_of_val(values));
    for value in values {
        buffer.extend_from_slice(&value.to_le_bytes());
    }
}

/// Read a little-endian `f32` vector out of the trailing raw section.
/// The length must be a whole number of 4-byte floats. Alignment-safe:
/// reads 4-byte chunks rather than casting the socket buffer.
pub fn le_bytes_to_f32_vec(bytes: &[u8]) -> Result<Vec<f32>, ProtocolError> {
    if !bytes.len().is_multiple_of(4) {
        return Err(ProtocolError::MalformedPayload(format!(
            "trailing vector section is {} bytes, not a multiple of 4",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

/// Serde adapter for a `Vec<[u8; 16]>` of UUID-shaped wire ids, encoding
/// each element as a CBOR byte string (major type 2) inside a CBOR array.
///
/// `serde_bytes` only flattens a single contiguous buffer; a vector of
/// distinct 16-byte ids must stay an array-of-byte-strings so each id
/// keeps its own framing. Use via `#[serde(with = "vec_byte_array16")]`.
pub mod vec_byte_array16 {
    use serde::de::{Deserializer, SeqAccess, Visitor};
    use serde::ser::SerializeSeq;
    use std::fmt;

    pub fn serialize<S>(v: &[[u8; 16]], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::ser::Serializer,
    {
        let mut seq = serializer.serialize_seq(Some(v.len()))?;
        for id in v {
            seq.serialize_element(serde_bytes::Bytes::new(id))?;
        }
        seq.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<[u8; 16]>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vec<[u8; 16]>;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a sequence of 16-byte byte strings")
            }
            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                // Clamp the pre-allocation: `size_hint` echoes the
                // CBOR array length the *client* declared, so a small
                // frame can claim a huge element count and force an
                // oversized up-front allocation (memory amplification).
                // Reserve a sane floor and let `push` grow to the real
                // size as elements actually decode.
                const PREALLOC_CAP: usize = 64;
                let hint = seq.size_hint().unwrap_or(0).min(PREALLOC_CAP);
                let mut out = Vec::with_capacity(hint);
                while let Some(super::ByteArray16(id)) = seq.next_element()? {
                    out.push(id);
                }
                Ok(out)
            }
        }
        deserializer.deserialize_seq(V)
    }
}

/// Serde adapter for `Option<Vec<[u8; 16]>>`, deferring to
/// [`vec_byte_array16`] for the `Some` case. Use via
/// `#[serde(with = "opt_vec_byte_array16")]`.
pub mod opt_vec_byte_array16 {
    use serde::de::Deserializer;

    pub fn serialize<S>(v: &Option<Vec<[u8; 16]>>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::ser::Serializer,
    {
        match v {
            None => serializer.serialize_none(),
            Some(inner) => {
                // Wrap so the inner Vec routes through `vec_byte_array16`.
                #[derive(serde::Serialize)]
                struct W<'a>(#[serde(with = "super::vec_byte_array16")] &'a [[u8; 16]]);
                serializer.serialize_some(&W(inner))
            }
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<Vec<[u8; 16]>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::Deserialize as _;
        #[derive(serde::Deserialize)]
        struct W(#[serde(with = "super::vec_byte_array16")] Vec<[u8; 16]>);
        let opt: Option<W> = Option::deserialize(deserializer)?;
        Ok(opt.map(|w| w.0))
    }
}

/// Serde adapter for `Option<[u8; 16]>`, encoding the `Some` payload as a
/// CBOR byte string (major type 2) rather than an array of `u8`.
///
/// `serde_bytes` cannot reach through `Option`: applied to an
/// `Option<[u8; 16]>` field it serializes the inner array element-wise,
/// producing a CBOR array. Routing the inner array through
/// `serde_bytes::Bytes` keeps a present id a single 16-byte byte string,
/// so every wire id has one encoding regardless of how it is wrapped. Use
/// via `#[serde(with = "opt_byte_array16")]`.
pub mod opt_byte_array16 {
    use serde::de::Deserializer;

    pub fn serialize<S>(v: &Option<[u8; 16]>, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::ser::Serializer,
    {
        match v {
            None => serializer.serialize_none(),
            Some(id) => serializer.serialize_some(serde_bytes::Bytes::new(id)),
        }
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Option<[u8; 16]>, D::Error>
    where
        D: Deserializer<'de>,
    {
        use serde::Deserialize as _;
        let id = Option::<super::ByteArray16>::deserialize(deserializer)?;
        Ok(id.map(|super::ByteArray16(bytes)| bytes))
    }
}

#[derive(serde::Deserialize)]
struct ByteArray16(#[serde(with = "byte_array16")] [u8; 16]);

/// A 16-byte wire id, accepting a CBOR byte string only.
pub mod byte_array16 {
    use serde::de::{Deserializer, Visitor};
    use serde::Serializer;

    pub fn serialize<S: Serializer>(id: &[u8; 16], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(id)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<[u8; 16], D::Error> {
        struct IdVisitor;

        impl Visitor<'_> for IdVisitor {
            type Value = [u8; 16];

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a 16-byte CBOR byte string")
            }

            fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Self::Value, E> {
                bytes
                    .try_into()
                    .map_err(|_| E::invalid_length(bytes.len(), &self))
            }
        }

        deserializer.deserialize_any(IdVisitor)
    }
}

/// An optional id whose key is omitted when absent.
pub mod opt_strict_byte_array16 {
    use serde::{Deserializer, Serializer};

    #[allow(clippy::ref_option)] // Serde passes a reference to the field.
    pub fn serialize<S: Serializer>(
        id: &Option<[u8; 16]>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        match id {
            Some(id) => super::byte_array16::serialize(id, serializer),
            None => serializer.serialize_none(),
        }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<[u8; 16]>, D::Error> {
        super::byte_array16::deserialize(deserializer).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
    struct Sample {
        a: u32,
        b: String,
    }

    #[test]
    fn round_trip_whole_buffer() {
        let s = Sample {
            a: 7,
            b: "hi".into(),
        };
        let bytes = to_cbor_bytes(&s);
        let back: Sample = from_cbor_bytes(&bytes).expect("decode");
        assert_eq!(s, back);
    }

    #[test]
    fn trailing_bytes_rejected() {
        let s = Sample {
            a: 1,
            b: "x".into(),
        };
        let mut bytes = to_cbor_bytes(&s);
        bytes.push(0xFF);
        assert!(from_cbor_bytes::<Sample>(&bytes).is_err());
    }

    #[test]
    fn prefix_reports_consumed_and_vector_round_trips() {
        let s = Sample {
            a: 3,
            b: "v".into(),
        };
        let vec = vec![1.0f32, -2.5, 3.25];
        let mut payload = to_cbor_bytes(&s);
        let cbor_len = payload.len();
        append_f32_le(&vec, &mut payload);

        let (back, consumed): (Sample, usize) = from_cbor_prefix(&payload).expect("prefix");
        assert_eq!(back, s);
        assert_eq!(consumed, cbor_len);
        let got = le_bytes_to_f32_vec(&payload[consumed..]).expect("vec");
        assert_eq!(got, vec);
    }

    #[test]
    fn ragged_vector_section_rejected() {
        assert!(le_bytes_to_f32_vec(&[0u8, 1, 2]).is_err());
    }

    #[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
    struct OptIdSample {
        #[serde(with = "super::opt_byte_array16")]
        id: Option<[u8; 16]>,
    }

    #[test]
    fn opt_byte_array16_some_encodes_as_byte_string() {
        let s = OptIdSample {
            id: Some([0xAB; 16]),
        };
        let bytes = to_cbor_bytes(&s);
        // The map has one entry keyed "id"; the value must be a 16-byte
        // CBOR byte string (major type 2, count 16 = 0x50), never a CBOR
        // array of u8 (major type 4, 0x90).
        assert!(
            bytes.windows(2).any(|w| w == [0x50, 0xAB]),
            "Some(id) did not encode as a 0x50 byte string: {bytes:02x?}"
        );
        assert!(
            !bytes.contains(&0x90),
            "Some(id) leaked a CBOR array header: {bytes:02x?}"
        );
        let back: OptIdSample = from_cbor_bytes(&bytes).expect("decode");
        assert_eq!(s, back);
    }

    #[test]
    fn opt_byte_array16_none_round_trips() {
        let s = OptIdSample { id: None };
        let bytes = to_cbor_bytes(&s);
        let back: OptIdSample = from_cbor_bytes(&bytes).expect("decode");
        assert_eq!(s, back);
    }

    #[test]
    fn opt_byte_array16_wrong_length_rejected() {
        // A 4-byte byte string under the "id" key must fail the length
        // check rather than silently truncate or pad.
        #[derive(serde::Serialize)]
        struct Bad {
            id: serde_bytes::ByteBuf,
        }
        let bytes = to_cbor_bytes(&Bad {
            id: serde_bytes::ByteBuf::from(vec![1u8, 2, 3, 4]),
        });
        assert!(from_cbor_bytes::<OptIdSample>(&bytes).is_err());
    }
}
