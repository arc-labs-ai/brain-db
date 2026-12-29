//! Byte-length caps for the field shapes of the wire spec's universal field
//! cap table (`spec/04_wire_protocol/07_error_handling.md` §16.9.1).

/// Free-form text: prose written for a human to read back. Bounds a client's
/// `reason_message` and any diagnostic the server relays in an error message.
pub const FREE_FORM_TEXT_MAX_BYTES: usize = 4096;
