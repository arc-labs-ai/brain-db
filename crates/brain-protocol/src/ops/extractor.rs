//! Extractor introspection request/response payloads.
//!
//! Extraction is always-on; there is no runtime enable/disable. The
//! only extractor wire op is the read-only `EXTRACTOR_LIST`.

/// Most extractors one `EXTRACTOR_LIST` page returns.
pub const EXTRACTOR_LIST_MAX_LIMIT: u32 = 1000;

/// Most extractor scope-index entries one `EXTRACTOR_LIST` page visits. A
/// page can end short of `limit`, even empty, with a `next_cursor` when it
/// visits this many entries that list nothing.
pub const EXTRACTOR_LIST_MAX_SCAN: usize = 4096;

/// `EXTRACTOR_LIST` (`0x0124`). One page of the extractors the effective
/// space resolves, in qualified-name order: the effective namespace's and the
/// system namespace's, a space's own declaration shadowing its namespace's.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExtractorListRequest {
    /// Page size, validated server-side to `1..=EXTRACTOR_LIST_MAX_LIMIT`.
    pub limit: u32,
    /// Empty on the first page; otherwise the opaque `next_cursor`.
    pub cursor: Vec<u8>,
    /// Effective identity this listing runs as, on behalf of the
    /// authenticated connection principal. `None` (the common case, and
    /// omitted on the wire) means the op runs as the connection's own
    /// key-bound identity.
    /// The listing is filtered to the effective namespace, so a shared-pool
    /// gateway sees what the tenant declared rather than its own.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<crate::ActAs>,
}

// ============================================================
// Response payloads
// ============================================================

/// One row in [`ExtractorListResponseFrame`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExtractorListItem {
    pub extractor_id: u32,
    pub namespace: String,
    pub name: String,
    /// `0`=pattern, `1`=classifier, `2`=llm.
    pub kind: u8,
    pub schema_version: u32,
    pub created_at_unix_nanos: u64,
}

/// `EXTRACTOR_LIST_RESP` (`0x01A4`). One page of the listing.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ExtractorListResponseFrame {
    pub items: Vec<ExtractorListItem>,
    /// Empty when the listing is exhausted; otherwise resume from it.
    pub next_cursor: Vec<u8>,
}
