//! Schema-op request payloads.
//!
//! Requests and responses for tenant schema revisions.

use crate::ops::memory::ActAs;

use super::parse_error::ParseError;
use super::validator::{SourceSpan, ValidationError, ValidationErrorCode};

/// The scope a `SCHEMA_UPLOAD` declares AT.
///
/// Declarations resolve narrowest-first — `(namespace, space)` →
/// `(namespace, base)` → `(system, base)` — so a space overlay adds
/// definitions one space can see without touching what the rest of the
/// namespace sees.
///
/// This is deliberately a two-state selector and **not** a space
/// identifier. The scope is the caller's own effective space (the one
/// `act_as` already resolved for this request), so there is nothing here
/// for a caller to point at someone else's space with.
///
/// It is also deliberately separate from `act_as`. Nearly every request
/// names a space — that is how a tenant addresses its own data — so
/// reading the upload scope off `act_as.space` would silently convert
/// every ordinary namespace-wide declaration into a per-space overlay
/// invisible to the tenant's other spaces. An overlay is a different
/// thing from a namespace schema, so it takes a different, explicit word
/// on the request.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    Eq,
    Hash,
    PartialEq,
    serde_repr::Serialize_repr,
    serde_repr::Deserialize_repr,
)]
#[repr(u8)]
pub enum SchemaScope {
    /// The tenant's namespace-wide base: every space in the namespace
    /// resolves these declarations. The default, and what every
    /// `SCHEMA_UPLOAD` meant before the field existed.
    #[default]
    Namespace = 0,
    /// An overlay at the caller's effective space. Only that space
    /// resolves these declarations; sibling spaces keep seeing the
    /// namespace base alone.
    Space = 1,
}

/// `SCHEMA_UPLOAD` (`0x0120`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaUploadRequest {
    /// Schema DSL source text.
    pub schema_document: String,
    /// Parse + validate without persisting. Identical to
    /// `SCHEMA_VALIDATE` when `true`.
    pub dry_run: bool,
    /// Optional effective identity (`act_as`), on behalf of the
    /// authenticated connection principal. When present the op runs as
    /// that `(namespace, space)` — every namespace check below binds to
    /// the effective namespace. `None` (omitted on the wire) means the
    /// connection's own key-bound identity. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// Where this document declares: the namespace base, or an overlay at
    /// the caller's effective space. See [`SchemaScope`] for why this is
    /// an explicit choice rather than one inferred from `act_as.space`.
    pub scope: SchemaScope,
}

/// `SCHEMA_GET` (`0x0121`). `version == 0` → active version.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaGetRequest {
    pub namespace: String,
    pub version: u32,
    /// Optional effective identity (`act_as`), on behalf of the
    /// authenticated connection principal. When present the op runs as
    /// that `(namespace, space)` — every namespace check below binds to
    /// the effective namespace. `None` (omitted on the wire) means the
    /// connection's own key-bound identity. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `SCHEMA_LIST` (`0x0122`). A zero limit requests all remaining entries.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaListRequest {
    pub namespace: String,
    pub limit: u32,
    pub cursor: Vec<u8>,
    /// Optional effective identity (`act_as`), on behalf of the
    /// authenticated connection principal. When present the op runs as
    /// that `(namespace, space)` — every namespace check below binds to
    /// the effective namespace. `None` (omitted on the wire) means the
    /// connection's own key-bound identity. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

/// `SCHEMA_VALIDATE` (`0x0123`). Dry-run; never touches storage.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaValidateRequest {
    pub schema_document: String,
    /// Optional effective identity (`act_as`), on behalf of the
    /// authenticated connection principal. When present the op runs as
    /// that `(namespace, space)` — every namespace check below binds to
    /// the effective namespace. `None` (omitted on the wire) means the
    /// connection's own key-bound identity. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// Explicit validation scope. Omission lets Brain resolve the scope.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub scope: Option<SchemaScope>,
}

/// `SCHEMA_REPLACE` (`0x0127`). Destructive counterpart to
/// `SCHEMA_UPLOAD`'s associative merge: drops every schema-declared
/// row in the namespace (predicates, relation_types, extractors) and
/// re-runs the apply path against the supplied DSL. Existing
/// statements / relations / entities whose predicate or relation_type
/// disappears stay as orphans — readable as plain memories, no longer
/// enriched from the typed-graph tables.
///
/// `force_drop_existing` MUST be `true`; the handler rejects a
/// `false` value with `InvalidRequest`. The explicit flag is a
/// confirmation step for an irreversible operation.
///
/// There is deliberately no [`SchemaScope`] here, unlike
/// [`SchemaUploadRequest`]. The drop half of a replace is keyed by
/// namespace alone — predicates, relation types and extractors have no
/// space in their key — so a "space-scoped" replace would delete the
/// whole namespace's declared vocabulary (every sibling space included)
/// and then re-declare only inside one space. An op whose destructive
/// reach is wider than the scope it names has no safe meaning, so it
/// isn't offered: REPLACE always acts on the namespace base.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaReplaceRequest {
    /// Schema DSL source text. Must declare the same namespace as
    /// the wire `namespace` field, or the handler rejects with
    /// `InvalidRequest`.
    pub schema_document: String,
    /// Confirmation flag — MUST be `true`. Reserved name to keep the
    /// client ergonomics symmetric with the destructive intent.
    pub force_drop_existing: bool,
    /// Optional effective identity (`act_as`), on behalf of the
    /// authenticated connection principal. When present the op runs as
    /// that `(namespace, space)` — every namespace check below binds to
    /// the effective namespace. `None` (omitted on the wire) means the
    /// connection's own key-bound identity. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// Which scope this operation narrows: the namespace base, or an
    /// overlay at the caller's effective space.
    ///
    /// A narrowing reaches exactly the declarations the named scope made.
    /// Dropping at the base leaves every space's own overlay standing;
    /// dropping in a space leaves the tenant's base standing, because a
    /// space may not narrow vocabulary its siblings resolve.
    ///
    /// ALWAYS ON THE WIRE, for the reason stated on
    /// [`SchemaUploadRequest::scope`].
    pub scope: SchemaScope,
}

/// Target kind for a `SCHEMA_DROP` request.
///
/// Entity types are deliberately absent: they are shared built-ins plus
/// per-tenant overrides, so dropping one would race rows in
/// other namespaces that reference the same shared type — the same
/// reason `SCHEMA_REPLACE` never drops them. The handler rejects any
/// other discriminant with `InvalidRequest`.
pub mod schema_drop_target {
    /// Drop a declared predicate.
    pub const PREDICATE: u8 = 0;
    /// Drop a declared relation_type.
    pub const RELATION_TYPE: u8 = 1;
}

/// `SCHEMA_DROP` (`0x0125`). The surgical counterpart to the
/// namespace-wide `SCHEMA_REPLACE`: removes (narrows) a single declared
/// predicate or relation_type from the active schema set, then bumps the
/// namespace to a new schema version whose document no longer declares
/// the dropped type. Requires `SCHEMA_ADMIN`, tenant-bound like `SCHEMA_REPLACE`.
///
/// Safety posture (mirrors `SCHEMA_REPLACE`'s explicit-confirmation
/// contract): dropping a type that still has live (non-tombstoned) rows
/// requires `force: true`. With live rows present and `force` unset the
/// handler rejects with `Conflict` and mutates nothing. A type with no
/// live rows drops without `force`. Existing rows on a dropped type stay
/// as orphans — readable as plain memories, no longer enriched from the
/// typed-graph tables — exactly as under `SCHEMA_REPLACE`.
///
/// No [`SchemaScope`] here either, for the same reason as
/// `SCHEMA_REPLACE`: the only droppable targets (predicate,
/// relation_type) are namespace-keyed, so there is no per-space row for
/// a space-scoped drop to remove. DROP always acts on the namespace
/// base.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaDropRequest {
    /// Namespace the target lives in. MUST equal the caller's own
    /// namespace, or the handler rejects with `Unauthorized`.
    pub namespace: String,
    /// One of [`schema_drop_target`]. Any other value → `InvalidRequest`.
    pub target_kind: u8,
    /// Namespace-local name of the predicate / relation_type to drop, or
    /// `<own-namespace>:<name>`. A foreign namespace prefix is refused.
    pub target_name: String,
    /// Confirmation flag required only when the target still has live
    /// rows. `false` with live rows present → `Conflict`, no mutation.
    pub force: bool,
    /// Optional effective identity (`act_as`), on behalf of the
    /// authenticated connection principal. When present the op runs as
    /// that `(namespace, space)` — every namespace check below binds to
    /// the effective namespace. `None` (omitted on the wire) means the
    /// connection's own key-bound identity. See [`ActAs`].
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    /// Which scope this operation narrows: the namespace base, or an
    /// overlay at the caller's effective space.
    ///
    /// A narrowing reaches exactly the declarations the named scope made.
    /// Dropping at the base leaves every space's own overlay standing;
    /// dropping in a space leaves the tenant's base standing, because a
    /// space may not narrow vocabulary its siblings resolve.
    ///
    /// ALWAYS ON THE WIRE, for the reason stated on
    /// [`SchemaUploadRequest::scope`].
    pub scope: SchemaScope,
}

// ============================================================
// Response payloads
// ============================================================

/// `SCHEMA_UPLOAD_RESP` (`0x01A0`).
///
/// `schema_version == 0` indicates the upload was rejected
/// (validation failure or dry_run). `validation_errors` carries
/// the structured error list when present.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaUploadResponse {
    pub namespace: String,
    pub schema_version: u32,
    pub validation_errors: Vec<SchemaValidationErrorWire>,
}

/// `SCHEMA_GET_RESP` (`0x01A1`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaGetResponse {
    pub namespace: String,
    pub schema_version: u32,
    /// The merged schema for this version, rendered back to DSL from the
    /// stored AST so the output is re-uploadable, falling back to the stored
    /// upload text when the AST cannot be rendered.
    pub schema_document: String,
    pub uploaded_at_unix_nanos: u64,
}

/// `SCHEMA_LIST_RESP` (`0x01A2`). Single-frame snapshot.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SchemaListResponseFrame {
    pub namespace: String,
    /// Newest first.
    pub items: Vec<SchemaListItemWire>,
    pub total: u32,
    pub next_cursor: Vec<u8>,
    pub is_final: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchemaListItemWire {
    pub schema_version: u32,
    pub uploaded_at_unix_nanos: u64,
    pub has_source_text: bool,
}

/// `SCHEMA_VALIDATE_RESP` (`0x01A3`).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SchemaValidateResponse {
    /// Namespace parsed from the document; `""` if parse failed
    /// before reaching `namespace`.
    pub namespace: String,
    /// `current_active + 1` if validation passed; `0` otherwise.
    pub would_be_version: u32,
    pub validation_errors: Vec<SchemaValidationErrorWire>,
}

/// `SCHEMA_REPLACE_RESP` (`0x01A7`). Carries the count of declared
/// rows dropped before the new schema landed. `version` is the new
/// active version (always > the pre-replace version).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SchemaReplaceResponse {
    pub namespace: String,
    pub schema_version: u32,
    pub dropped_count: u32,
    pub validation_errors: Vec<SchemaValidationErrorWire>,
}

/// `SCHEMA_DROP_RESP` (`0x01A5`). `schema_version` is the new active
/// version after the narrow, or `0` when nothing was dropped (the target
/// was not a declared type) or the drop was rejected. `dropped` is
/// `true` only when a declared row was actually removed. `live_rows` is
/// the count of live rows found referencing the target — non-zero and
/// `dropped == false` means the drop was refused for lack of `force`.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SchemaDropResponse {
    pub namespace: String,
    pub schema_version: u32,
    /// Echo of the requested target kind.
    pub target_kind: u8,
    /// Echo of the requested target local name.
    pub target_name: String,
    /// `true` when a declared row was removed and the version bumped.
    pub dropped: bool,
    /// Live (non-tombstoned) rows found referencing the target.
    pub live_rows: u32,
    pub validation_errors: Vec<SchemaValidationErrorWire>,
}

/// One structured schema error with a stable machine-readable `code`.
/// `line` and `column` are 1-based; zero location fields mean unlocated.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SchemaValidationErrorWire {
    pub code: String,
    pub message: String,
    pub line: u32,
    pub column: u32,
    pub length: u32,
    /// `0` info / `1` warning / `2` error. Validation errors use `2`.
    pub severity: u8,
}

const MAX_VALIDATION_ERRORS: usize = 64;
const MAX_VALIDATION_MESSAGE_BYTES: usize = 1024;
const ERROR_SEVERITY: u8 = 2;

impl SchemaValidationErrorWire {
    /// Return the first validation errors up to the response limit.
    #[must_use]
    pub fn from_validation_errors<'a>(
        errors: impl IntoIterator<Item = &'a ValidationError>,
    ) -> Vec<Self> {
        errors
            .into_iter()
            .take(MAX_VALIDATION_ERRORS)
            .map(Self::from)
            .collect()
    }

    fn new(code: &str, message: &str, span: Option<SourceSpan>) -> Self {
        let (line, column, length) = span
            .filter(|span| span.line != 0 && span.column != 0)
            .map_or((0, 0, 0), |span| (span.line, span.column, span.length));
        Self {
            code: code.to_owned(),
            message: message[..message.floor_char_boundary(MAX_VALIDATION_MESSAGE_BYTES)]
                .to_owned(),
            line,
            column,
            length,
            severity: ERROR_SEVERITY,
        }
    }
}

impl From<&ParseError> for SchemaValidationErrorWire {
    fn from(error: &ParseError) -> Self {
        let (code, line, column, length) = match error {
            ParseError::Syntax { line, col, .. } => ("Syntax", *line, *col, 0),
            ParseError::InvalidNumber { line, col, .. } => ("InvalidNumber", *line, *col, 0),
            ParseError::InvalidJson { line, col, .. } => ("InvalidJson", *line, *col, 0),
            ParseError::InvalidDuration { line, col, .. } => ("InvalidDuration", *line, *col, 0),
            ParseError::InvalidCost { line, col, .. } => ("InvalidCost", *line, *col, 0),
            ParseError::MissingField { line, col, .. } => ("MissingField", *line, *col, 0),
            ParseError::BudgetExceeded { line, col, .. } => {
                ("SchemaBudgetExceeded", *line, *col, 0)
            }
            ParseError::InvalidStructuralSlot {
                line, col, value, ..
            } => (
                "InvalidRoleShape",
                *line,
                *col,
                u32::try_from(value.chars().count()).unwrap_or(0),
            ),
        };
        let span = u32::try_from(line)
            .ok()
            .zip(u32::try_from(column).ok())
            .map(|(line, column)| SourceSpan {
                line,
                column,
                length,
            });
        Self::new(code, &error.to_string(), span)
    }
}

impl From<&ValidationError> for SchemaValidationErrorWire {
    fn from(error: &ValidationError) -> Self {
        let code = match error.code {
            ValidationErrorCode::NamespaceMissing => "NamespaceMissing",
            ValidationErrorCode::NamespaceInvalidIdentifier => "NamespaceInvalidIdentifier",
            ValidationErrorCode::DuplicateDefinition => "DuplicateDefinition",
            ValidationErrorCode::UnresolvedTypeRef => "UnresolvedTypeRef",
            ValidationErrorCode::PredicateKindObjectMismatch => "PredicateKindObjectMismatch",
            ValidationErrorCode::RelationCardinalitySymmetricInvalid => {
                "RelationCardinalitySymmetricInvalid"
            }
            ValidationErrorCode::RelationHierarchyTierTooLow => "RelationHierarchyTierTooLow",
            ValidationErrorCode::ExtractorMissingRequired => "ExtractorMissingRequired",
            ValidationErrorCode::ExtractorDuplicateField => "ExtractorDuplicateField",
            ValidationErrorCode::ExtractorInvalidConfig => "ExtractorInvalidConfig",
            ValidationErrorCode::AttributeUniqueOnRefType => "AttributeUniqueOnRefType",
            ValidationErrorCode::DefaultIncompatibleWithType => "DefaultIncompatibleWithType",
            ValidationErrorCode::NameInvalidIdentifier => "NameInvalidIdentifier",
            ValidationErrorCode::NameTooLong => "NameTooLong",
            ValidationErrorCode::SchemaBudgetExceeded => "SchemaBudgetExceeded",
            ValidationErrorCode::InvalidLabelGroup => "InvalidLabelGroup",
            ValidationErrorCode::InvalidRoleShape => "InvalidRoleShape",
            ValidationErrorCode::UnknownSchemaReference => "UnknownSchemaReference",
            ValidationErrorCode::SchemaNameConflict => "SchemaNameConflict",
        };
        Self::new(code, &error.message, error.source_span)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_responses_refuse_foreign_fields() {
        let mut get = serde_json::json!({
            "namespace": "acme",
            "schema_version": 1,
            "schema_document": "namespace acme",
            "uploaded_at_unix_nanos": 1
        });
        assert!(serde_json::from_value::<SchemaGetResponse>(get.clone()).is_ok());
        get["foreign"] = serde_json::json!(1);
        assert!(serde_json::from_value::<SchemaGetResponse>(get).is_err());

        let mut item = serde_json::json!({
            "schema_version": 1,
            "uploaded_at_unix_nanos": 1,
            "has_source_text": true
        });
        assert!(serde_json::from_value::<SchemaListItemWire>(item.clone()).is_ok());
        item["foreign"] = serde_json::json!(1);
        assert!(serde_json::from_value::<SchemaListItemWire>(item).is_err());
    }
}
