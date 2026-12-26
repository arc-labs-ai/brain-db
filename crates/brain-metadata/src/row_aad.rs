//! Rendering of the associated data a sealed row payload authenticates.

use brain_crypto::Binding;

/// What the associated data's subject component renders as for a row that
/// names no subject.
///
/// Not 32 hex digits, and a subject always renders as exactly that, so no
/// subject id can produce this string. That is what stops a space-sealed
/// payload from being presentable as some subject's own, and a
/// reassignment that moved only the column leaves a payload that opens
/// under neither key.
pub const SPACE_KEYED: &str = "space";

/// Append `bytes` to `out` as lowercase hex, two digits per byte.
pub fn push_hex(out: &mut String, bytes: &[u8]) {
    use std::fmt::Write;
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
}

/// The crypto binding a row's associated data seals under.
pub trait RowBinding {
    /// The row binding: the payload is authenticated against the
    /// scope-qualified row id and the row class, so it opens on no other
    /// row, subject, space, instant or class.
    fn binding(&self) -> Binding<'_>;
}
