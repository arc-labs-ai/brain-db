//! Shared request limits and field validation for operation handlers.
//!
//! Limits on stored fields apply at write time. `SCHEMA_GET`,
//! `STATEMENT_GET`, `RELATION_GET` and `MEMORY_INSPECT` take no limit
//! argument, so a stored value too large to frame makes that resource
//! permanently unreadable with nothing the client can pass to recover it.
//! A refused write is something the caller can retry smaller; a refused read
//! of data already stored is not.
//!
//! Each cap is either derived from a constraint named in its own comment or
//! labelled policy; there is no third kind.

use crate::error::OpError;

/// Identifier-ish string cap from the wire spec's universal field-cap table
/// (§16.9.1): a name a caller types, looks up and indexes on.
const IDENTIFIER_STRING_MAX_BYTES: usize = 256;

/// Free-form text cap from the wire spec's universal field-cap table (§16.9.1):
/// prose a human writes for another human to read back.
const FREE_FORM_TEXT_MAX_BYTES: usize = 4096;

/// Opaque blob cap from the wire spec's universal field-cap table (§16.9.1):
/// bytes the server stores and returns without interpreting.
const OPAQUE_BLOB_MAX_BYTES: usize = 64 * 1024;

/// Maximum bytes in relation properties. The WAL `RelationLink` payload reads
/// this blob with `read_blob`, which refuses any length above its own cap, so a
/// larger stored value makes the record undecodable on replay.
pub const RELATION_PROPERTIES_MAX_BYTES: usize =
    brain_storage::wal::payload::RESPONSE_BLOB_MAX as usize;

/// The WAL `RelationLink` payload must store relation properties within the
/// blob length that its replay reader accepts, or the record becomes
/// undecodable on replay.
const _: () = assert!(
    RELATION_PROPERTIES_MAX_BYTES <= brain_storage::wal::payload::RESPONSE_BLOB_MAX as usize,
    "relation properties must fit the WAL reader's response blob cap"
);

/// Maximum bytes in an entity name or alias — the spec's identifier-ish cap.
/// `ENTITY_RESOLVE` checks a candidate against this same bound, so every name
/// that can be stored is a name that can be resolved; normalized names are also
/// redb index keys, which the same cap keeps small.
pub const ENTITY_NAME_MAX_BYTES: usize = IDENTIFIER_STRING_MAX_BYTES;

/// Maximum bytes in a session title — the spec's identifier-ish cap. A title is
/// a short label a caller names a session by and reads back on every
/// `SESSION_LIST` row, which is the field shape that table governs.
pub const SESSION_TITLE_MAX_BYTES: usize = IDENTIFIER_STRING_MAX_BYTES;

/// Maximum bytes in one audit reason message — the spec's free-form text cap.
/// A reason is prose an operator writes and another operator reads off a
/// tombstone row.
pub const REASON_MESSAGE_MAX_BYTES: usize = FREE_FORM_TEXT_MAX_BYTES;

/// Maximum bytes in a statement text or blob value — the spec's opaque-blob
/// cap. The server stores the value and hands it back uninterpreted, which is
/// the field shape that row governs. The framing and WAL ceilings that also
/// bound it sit two orders of magnitude higher, so this is what binds.
pub const STATEMENT_VALUE_MAX_BYTES: usize = OPAQUE_BLOB_MAX_BYTES;

/// Maximum bytes in a predicate or relation-type qualified name.
///
/// Policy. Nothing binds this: both halves of a `namespace:name` intern to
/// integer ids before any key is built, and the spec's identifier-ish cap
/// applied to a two-part name would give 513. Ninety-six bounds the registry
/// key while covering any namespace and identifier a caller declares.
pub const QNAME_MAX_BYTES: usize = 96;

/// Maximum bytes in one procedural category.
///
/// Policy. A category is a short label with no storage or wire constraint on
/// it; the spec's identifier-ish cap would allow 256. Sixty-four bounds registry
/// and renderer work without reaching any label in use.
pub const CATEGORY_MAX_BYTES: usize = 64;

/// Maximum bytes in query text.
///
/// Policy, and deliberately not derived. The only real bound on query text is
/// the request frame, a thousand times wider, and a cap that large would stop
/// being a cap on parser and planner work — which is the whole reason this one
/// exists. Sixteen KiB leaves room for substantial filter expressions.
pub const QUERY_TEXT_MAX_BYTES: usize = 16 * 1024;

/// Maximum bytes in a memory recall cue — the query-text cap.
pub const RECALL_CUE_MAX_BYTES: usize = QUERY_TEXT_MAX_BYTES;

/// Maximum bytes in a text goal for planning or reasoning — the query-text cap.
pub const REASONING_TEXT_MAX_BYTES: usize = QUERY_TEXT_MAX_BYTES;

/// Maximum bytes in an acting space name — the spec's identifier-ish cap.
pub const SPACE_STRING_MAX_BYTES: usize = IDENTIFIER_STRING_MAX_BYTES;

/// Maximum bytes in a space metadata blob — the spec's opaque-blob cap.
pub const SPACE_METADATA_MAX_BYTES: usize = OPAQUE_BLOB_MAX_BYTES;

/// Maximum bytes in entity-resolution context — the spec's free-form text cap.
pub const RESOLUTION_CONTEXT_MAX_BYTES: usize = FREE_FORM_TEXT_MAX_BYTES;

/// Maximum bytes in an entity name prefix filter — the entity name cap.
pub const NAME_PREFIX_MAX_BYTES: usize = ENTITY_NAME_MAX_BYTES;

/// Maximum bytes in a schema drop target — the qualified-name cap.
pub const SCHEMA_DROP_TARGET_MAX_BYTES: usize = QNAME_MAX_BYTES;

/// Policy limit on kind filter entries in a memory list request.
pub const MEMORY_LIST_KINDS_MAX_ENTRIES: usize = 64;

/// Policy limit on entries per space list request.
pub const SPACE_LIST_MAX_LIMIT: usize = 1000;

/// Policy limit on sessions one exact space's SESSION_LIST returns; a limit
/// of 0 reads this many.
pub const SESSION_LIST_MAX_LIMIT: usize = 1000;

/// Maximum bytes in one uploaded schema document.
///
/// Policy. The framing and WAL ceilings that also bound an upload sit sixteen
/// times higher, and the merged result is held separately by
/// [`MERGED_SCHEMA_SOURCE_MAX_BYTES`]. One MiB is what bounds parsing and
/// validation work for a single client-supplied document.
pub const SCHEMA_DOCUMENT_MAX_BYTES: usize = 1024 * 1024;

/// CBOR envelope around the one copy of the merged source in a
/// `SchemaGetResponse`: the map header, five text map keys, the namespace at
/// `ENTITY_NAME_MAX_BYTES`, three integers, and the source's own length prefix.
/// Those parts sum to under 512 bytes; one KiB is that rounded up, so the
/// budget below is never optimistic.
const SCHEMA_GET_ENVELOPE_MAX_BYTES: usize = 1024;

/// Maximum bytes in the merged schema source. `SCHEMA_GET` returns the whole
/// source in one CBOR body and takes no limit argument, so a source that cannot
/// be framed is a schema that can never be read back. The response carries the
/// source once, which makes the budget the frame payload ceiling less the
/// envelope around it.
pub const MERGED_SCHEMA_SOURCE_MAX_BYTES: usize =
    brain_protocol::MAX_PAYLOAD_BYTES - SCHEMA_GET_ENVELOPE_MAX_BYTES;

/// A `SchemaGetResponse` carries the merged source once plus its envelope,
/// and `SCHEMA_GET` takes no limit argument, so both must fit one frame
/// payload or a stored schema becomes permanently unreadable.
const _: () = assert!(
    MERGED_SCHEMA_SOURCE_MAX_BYTES + SCHEMA_GET_ENVELOPE_MAX_BYTES
        <= brain_protocol::MAX_PAYLOAD_BYTES,
    "the merged schema source and its envelope must fit one frame payload"
);

/// One uploaded document is merged into the source, so a document cap above
/// the merged-source cap would admit an upload that can never be read back.
const _: () = assert!(
    SCHEMA_DOCUMENT_MAX_BYTES <= MERGED_SCHEMA_SOURCE_MAX_BYTES,
    "an uploaded document must fit the merged schema source cap"
);

/// Reject one client-supplied field when its byte length exceeds its cap.
///
/// The rejection names the offending input and both sides of the comparison
/// as separate parts, so the dispatcher can put them on the wire as
/// `ErrorDetails` and a client can branch on which input it got wrong
/// without parsing the sentence.
pub fn check_byte_len(field: &str, len: usize, max: usize) -> Result<(), OpError> {
    if len > max {
        return Err(OpError::InvalidField {
            field: field.to_owned(),
            expected: Some(format!("at most {max} bytes")),
            actual: Some(format!("{len} bytes")),
            reason: format!("{field} exceeds cap ({len} > {max} bytes)"),
        });
    }
    Ok(())
}

/// Reject blank text and text containing ASCII control characters.
pub fn check_printable(field: &str, value: &str) -> Result<(), OpError> {
    let actual = if value.bytes().any(|byte| byte.is_ascii_control()) {
        "contains an ASCII control character"
    } else if value.trim().is_empty() {
        "blank after trimming"
    } else {
        return Ok(());
    };
    Err(OpError::InvalidField {
        field: field.to_owned(),
        expected: Some("nonblank text without ASCII control characters".to_owned()),
        actual: Some(actual.to_owned()),
        reason: format!("{field} {actual}"),
    })
}

/// Reject one client-supplied field when its entry count exceeds its cap.
pub fn check_entry_count(field: &str, count: usize, max: usize) -> Result<(), OpError> {
    if count > max {
        return Err(OpError::InvalidField {
            field: field.to_owned(),
            expected: Some(format!("at most {max} entries")),
            actual: Some(format!("{count} entries")),
            reason: format!("{field} exceeds cap ({count} > {max} entries)"),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_byte_len_reports_client_actionable_error() {
        assert!(check_byte_len("title", 4, 4).is_ok());
        let err = check_byte_len("title", 5, 4).expect_err("oversize input must fail");
        let OpError::InvalidField {
            field,
            expected,
            actual,
            reason,
        } = err
        else {
            panic!("oversize input must report the offending field");
        };
        assert_eq!(field, "title");
        assert_eq!(expected.as_deref(), Some("at most 4 bytes"));
        assert_eq!(actual.as_deref(), Some("5 bytes"));
        assert!(reason.contains("title") && reason.contains('5') && reason.contains('4'));
    }

    #[test]
    fn check_entry_count_reports_client_actionable_error() {
        let max = MEMORY_LIST_KINDS_MAX_ENTRIES;
        assert!(check_entry_count("kinds", max, max).is_ok());
        let err = check_entry_count("kinds", max + 1, max).expect_err("excess entries must fail");
        let OpError::InvalidField {
            field,
            expected,
            actual,
            ..
        } = err
        else {
            panic!("excess entries must report the offending field");
        };
        assert_eq!(field, "kinds");
        assert_eq!(expected.as_deref(), Some("at most 64 entries"));
        assert_eq!(actual.as_deref(), Some("65 entries"));
    }

    #[test]
    fn check_printable_accepts_nonblank_text() {
        assert!(check_printable("act_as.space", " é ").is_ok());
    }

    #[test]
    fn check_printable_refuses_ascii_controls_and_blank_text() {
        for value in ["room\n", "a\x7fb", "", " \u{2003} "] {
            let err = check_printable("act_as.space", value).expect_err("invalid text must fail");
            assert!(matches!(err, OpError::InvalidField { field, .. } if field == "act_as.space"));
        }
    }
}
