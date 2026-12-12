//! Bytes-on-the-wire plumbing. Frame header, frame envelope, CRC32C
//! checksums and the `Opcode` enum live here; the CBOR payload helpers
//! are the crate-private `cbor` module.
//! No operation semantics — nothing in this module knows what an
//! `EncodeRequest` is, only how to put bytes onto and pull bytes off of
//! the wire.

pub mod crc;
pub mod frame;
pub mod header;
pub mod opcode;
