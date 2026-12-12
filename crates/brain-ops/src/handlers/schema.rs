//! Schema reads from the caller's exact generation.

use brain_core::StatementKind;
use brain_metadata::schema::store::{
    declaring_scope, effective_schema, schema_get, schema_list, EffectiveSchemaError,
};
use brain_metadata::space_schema::{read_space_schema, SpaceSchemaDecls};
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_metadata::tables::scope::SPACE_BASE;
use brain_metadata::{DeclScope, RowScope, SchemaVersionRow};
use brain_protocol::schema::render::render_schema_verified;
use brain_protocol::schema::{
    CardinalityAst, EntityTypeDef, ObjectTypeDecl, PredicateDef, RelationTypeDef, Schema,
    SchemaItem, StatementKindAst,
};
use brain_protocol::{
    SchemaGetRequest, SchemaGetResponse, SchemaListItemWire, SchemaListRequest,
    SchemaListResponseFrame,
};

use crate::error::OpError;
use crate::handlers::schema_scope;

/// SCHEMA_GET from one read transaction of the caller's exact generation,
/// which owns `scope`.
///
/// The caller's own namespace answers with the space's active schema: version
/// 0 or the active version renders its declarations qualified under that
/// namespace, and any other version is NotFound, because a space keeps only
/// its active schema. A space that declared no schema uses its namespace
/// schema. The `brain`
/// system namespace answers from the system schema seeded into the
/// generation. Any other namespace is NotFound.
///
/// # Errors
/// NotFound as above, and Internal for a store fault or a declaration the
/// schema language cannot express.
pub fn schema_get_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    caller_namespace: &str,
    req: SchemaGetRequest,
    namespace_schema: impl FnOnce(&str, u32) -> Result<SchemaGetResponse, OpError>,
) -> Result<SchemaGetResponse, OpError> {
    let namespace = readable_namespace(caller_namespace, req.namespace)?;
    if namespace == SYSTEM_SCHEMA_NAMESPACE {
        return stored_schema_get(
            txn,
            DeclScope::space(&namespace, scope.space_id_bytes),
            req.version,
        );
    }
    let Some(active) = read_space_schema(txn, scope)
        .map_err(|e| OpError::Internal(format!("space schema read: {e}")))?
    else {
        return namespace_schema(&namespace, req.version);
    };
    if req.version != 0 && req.version != active.version() {
        return Err(OpError::NotFound {
            what: "schema",
            detail: format!("namespace={namespace:?} version={}", req.version),
        });
    }
    let schema_document = render_space_schema(&namespace, active.decls())?;
    Ok(SchemaGetResponse {
        namespace,
        schema_version: active.version(),
        schema_document,
        uploaded_at_unix_nanos: 0,
    })
}

/// The namespace a schema read names, an empty one meaning the caller's own.
/// Only their own namespace and the always-public `brain` system namespace
/// are readable; any other is NotFound.
fn readable_namespace(caller_name: &str, requested: String) -> Result<String, OpError> {
    let namespace = if requested.is_empty() {
        caller_name.to_owned()
    } else {
        requested
    };
    if caller_may_read_namespace(caller_name, &namespace) {
        Ok(namespace)
    } else {
        Err(no_active_schema(&namespace))
    }
}

/// The refusal for a namespace with no readable schema. A foreign namespace
/// gets the same answer, so it cannot be probed for existence.
fn no_active_schema(namespace: &str) -> OpError {
    OpError::NotFound {
        what: "schema",
        detail: format!("no active schema for namespace {namespace:?}"),
    }
}

/// Reads a namespace's schema in the namespace metadata store.
pub fn namespace_schema_get(
    txn: &redb::ReadTransaction,
    namespace: &str,
    version: u32,
) -> Result<SchemaGetResponse, OpError> {
    stored_schema_get(txn, DeclScope::base(namespace), version)
}

/// SCHEMA_GET over the schema version tables at `scope`.
fn stored_schema_get(
    rtxn: &redb::ReadTransaction,
    scope: DeclScope<'_>,
    version: u32,
) -> Result<SchemaGetResponse, OpError> {
    let namespace = scope.namespace();
    if version == 0 {
        let effective = effective_schema(rtxn, scope)
            .map_err(map_effective_schema_error)?
            .ok_or_else(|| no_active_schema(namespace))?;
        let row = effective.reported_row();
        let schema_document = render_schema_verified(effective.schema())
            .or_else(|| row.source_text.clone())
            .unwrap_or_default();
        return Ok(SchemaGetResponse {
            namespace: namespace.to_owned(),
            schema_version: row.version,
            schema_document,
            uploaded_at_unix_nanos: row.uploaded_at_unix_nanos,
        });
    }

    let read_space = declaring_scope(rtxn, scope)
        .map_err(schema_scope::map_schema_store_error)?
        .unwrap_or(scope.space_id());
    let row = schema_get(rtxn, DeclScope::space(namespace, read_space), version)
        .map_err(schema_scope::map_schema_store_error)?
        .ok_or_else(|| OpError::NotFound {
            what: "schema",
            detail: format!("namespace={namespace:?} version={version}"),
        })?;

    // `source_text` is the single document uploaded for this version. Since
    // UPLOAD became additive, that document is only a fragment of what the
    // version actually declares — the merged AST in `source` is the schema —
    // so the document handed back is rendered from the AST, which is also
    // what makes `schema get` output re-uploadable. Falls back to the stored
    // text if the AST holds something the DSL cannot express.
    let schema_document =
        serde_json::from_slice::<brain_protocol::schema::ast::Schema>(&row.source)
            .ok()
            .and_then(|s| render_schema_verified(&s))
            .or(row.source_text)
            .unwrap_or_default();

    Ok(SchemaGetResponse {
        namespace: row.namespace,
        schema_version: row.version,
        schema_document,
        uploaded_at_unix_nanos: row.uploaded_at_unix_nanos,
    })
}

fn map_effective_schema_error(err: EffectiveSchemaError) -> OpError {
    match err {
        EffectiveSchemaError::Store(err) => schema_scope::map_schema_store_error(err),
        EffectiveSchemaError::Decode { .. } | EffectiveSchemaError::ForeignNamespace { .. } => {
            OpError::Internal(err.to_string())
        }
    }
}

/// The space's declarations qualified under `namespace`, as one schema
/// document. A predicate states its kind (`Any` when unconstrained), `object:
/// Any`, its statefulness and volatility; a relation type names each endpoint
/// by its local name, `Any` when unconstrained, at `many_to_many`.
///
/// # Errors
/// Internal when the document does not parse back to the same declarations.
fn render_space_schema(namespace: &str, decls: &SpaceSchemaDecls) -> Result<String, OpError> {
    let local = |qualified: &str| -> Option<String> {
        qualified
            .split_once(':')
            .filter(|(owner, _)| *owner == namespace)
            .map(|(_, name)| name.to_owned())
    };
    let endpoint = |name: Option<&str>| {
        name.and_then(|name| name.split_once(':'))
            .map_or_else(|| "Any".to_owned(), |(_, local)| local.to_owned())
    };
    let entity_types = decls.entity_types().filter_map(|name| {
        local(name.as_str()).map(|name| {
            SchemaItem::EntityType(EntityTypeDef {
                name,
                attributes: Vec::new(),
            })
        })
    });
    let predicates = decls.predicates().filter_map(|decl| {
        local(decl.name().as_str()).map(|name| {
            SchemaItem::Predicate(PredicateDef {
                name,
                kind: decl
                    .kind()
                    .map_or(StatementKindAst::Any, statement_kind_ast),
                subject: None,
                object: ObjectTypeDecl::Any,
                stateful: Some(decl.is_stateful()),
                volatile: decl.volatile(),
                description: None,
                retention: None,
            })
        })
    });
    let relation_types = decls.relation_types().filter_map(|decl| {
        local(decl.name().as_str()).map(|name| {
            SchemaItem::RelationType(RelationTypeDef {
                name,
                from_type: endpoint(decl.from()),
                to_type: endpoint(decl.to()),
                cardinality: CardinalityAst::ManyToMany,
                symmetric: false,
                hierarchy: None,
                properties: Vec::new(),
                description: None,
            })
        })
    });
    let schema = Schema {
        namespace: namespace.to_owned(),
        items: entity_types
            .chain(predicates)
            .chain(relation_types)
            .collect(),
        source: None,
    };
    render_schema_verified(&schema).ok_or_else(|| {
        OpError::Internal(format!(
            "the space schema of namespace {namespace:?} is not expressible as a schema document"
        ))
    })
}

fn statement_kind_ast(kind: StatementKind) -> StatementKindAst {
    match kind {
        StatementKind::Fact => StatementKindAst::Fact,
        StatementKind::Preference => StatementKindAst::Preference,
        StatementKind::Event => StatementKindAst::Event,
        StatementKind::Attribute => StatementKindAst::Attribute,
        StatementKind::Relation => StatementKindAst::Relation,
        StatementKind::Directive => StatementKindAst::Directive,
        // A space schema admits built-in kinds only.
        StatementKind::Custom(_) => StatementKindAst::Any,
    }
}

// ---------------------------------------------------------------------------
// SCHEMA_LIST
// ---------------------------------------------------------------------------

/// SCHEMA_LIST from one read transaction of the caller's exact generation,
/// which owns `scope`.
///
/// The caller's own namespace lists the space's active version alone, since a
/// space keeps no earlier versions; a space that declared no schema lists
/// nothing. The `brain` system namespace lists the system schema seeded into
/// the generation. Any other namespace lists nothing.
///
/// # Errors
/// InvalidField for a cursor of another scope, and Internal for a store fault.
pub fn schema_list_in(
    txn: &redb::ReadTransaction,
    scope: RowScope,
    caller_namespace: &str,
    req: SchemaListRequest,
) -> Result<SchemaListResponseFrame, OpError> {
    let listing = SchemaListing::of(caller_namespace, scope.space_id_bytes, req)?;
    let Some(namespace) = listing.readable(caller_namespace) else {
        return Ok(listing.empty());
    };
    if namespace == SYSTEM_SCHEMA_NAMESPACE {
        let rows = stored_schema_rows(txn, DeclScope::space(namespace, listing.space))?;
        return Ok(listing.page(rows));
    }
    let active = read_space_schema(txn, scope)
        .map_err(|e| OpError::Internal(format!("space schema read: {e}")))?;
    let space_rows = active
        .map(|active| SchemaListItemWire {
            schema_version: active.version(),
            uploaded_at_unix_nanos: 0,
            has_source_text: false,
        })
        .into_iter()
        .collect();
    Ok(listing.page(SchemaRows {
        space: space_rows,
        base: Vec::new(),
    }))
}

/// A SCHEMA_LIST request resolved against its caller: the namespace it names
/// (an empty one meaning the caller's own), the space whose overlay it lists,
/// and where a cursor resumes it.
struct SchemaListing {
    req: SchemaListRequest,
    space: [u8; 16],
    resume_after: Option<(SchemaCursorSegment, u32)>,
}

/// One scope's listed versions, newest first: the space overlay's, then the
/// namespace base's.
struct SchemaRows {
    space: Vec<SchemaListItemWire>,
    base: Vec<SchemaListItemWire>,
}

impl SchemaListing {
    fn of(caller_name: &str, space: [u8; 16], req: SchemaListRequest) -> Result<Self, OpError> {
        let req = SchemaListRequest {
            namespace: if req.namespace.is_empty() {
                caller_name.to_owned()
            } else {
                req.namespace
            },
            ..req
        };
        let resume_after =
            decode_schema_cursor(DeclScope::space(&req.namespace, space), &req.cursor)?;
        Ok(Self {
            req,
            space,
            resume_after,
        })
    }

    /// The listed namespace when the caller may read it.
    fn readable(&self, caller_name: &str) -> Option<&str> {
        caller_may_read_namespace(caller_name, &self.req.namespace)
            .then_some(self.req.namespace.as_str())
    }

    /// The answer for a namespace the caller may not read: the shape of a
    /// namespace with no declared schema, so a foreign tenant's declarations
    /// cannot be probed for existence.
    fn empty(self) -> SchemaListResponseFrame {
        SchemaListResponseFrame {
            namespace: self.req.namespace,
            items: Vec::new(),
            total: 0,
            next_cursor: Vec::new(),
            is_final: true,
        }
    }

    fn page(self, rows: SchemaRows) -> SchemaListResponseFrame {
        let scope = DeclScope::space(&self.req.namespace, self.space);
        let (space_rows, base_rows) = (rows.space, rows.base);
        let total = (space_rows.len() + base_rows.len()) as u32;
        let (space_start, base_start) = match self.resume_after {
            Some((SchemaCursorSegment::Base, version)) => (
                space_rows.len(),
                base_rows.partition_point(|row| row.schema_version >= version),
            ),
            Some((SchemaCursorSegment::Overlay, version)) => (
                space_rows.partition_point(|row| row.schema_version >= version),
                0,
            ),
            None => (0, 0),
        };
        let space_remaining = &space_rows[space_start..];
        let base_remaining = &base_rows[base_start..];
        let remaining_len = space_remaining.len() + base_remaining.len();
        let page_len = if self.req.limit == 0 {
            remaining_len
        } else {
            remaining_len.min(self.req.limit as usize)
        };
        let is_final = page_len == remaining_len;
        let next_cursor = if is_final {
            Vec::new()
        } else if page_len <= space_remaining.len() {
            encode_schema_cursor(
                scope,
                SchemaCursorSegment::Overlay,
                space_remaining[page_len - 1].schema_version,
            )
        } else {
            let row = &base_remaining[page_len - space_remaining.len() - 1];
            encode_schema_cursor(scope, SchemaCursorSegment::Base, row.schema_version)
        };
        let items = space_remaining
            .iter()
            .chain(base_remaining)
            .take(page_len)
            .cloned()
            .collect();
        SchemaListResponseFrame {
            namespace: self.req.namespace,
            items,
            total,
            next_cursor,
            is_final,
        }
    }
}

/// The versions stored in the schema version tables for `scope`'s overlay,
/// none for a base scope, and for its namespace base.
fn stored_schema_rows(
    rtxn: &redb::ReadTransaction,
    scope: DeclScope<'_>,
) -> Result<SchemaRows, OpError> {
    let listed = |rows: Vec<SchemaVersionRow>| {
        rows.into_iter()
            .map(|row| SchemaListItemWire {
                schema_version: row.version,
                uploaded_at_unix_nanos: row.uploaded_at_unix_nanos,
                has_source_text: row.source_text.is_some(),
            })
            .collect()
    };
    let space = if scope.space_id() == SPACE_BASE {
        Vec::new()
    } else {
        schema_list(rtxn, scope).map_err(schema_scope::map_schema_store_error)?
    };
    let base = schema_list(rtxn, DeclScope::base(scope.namespace()))
        .map_err(schema_scope::map_schema_store_error)?;
    Ok(SchemaRows {
        space: listed(space),
        base: listed(base),
    })
}

const SCHEMA_CURSOR_HEADER_LEN: usize = 1 + 16 + 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SchemaCursorSegment {
    Overlay = 0,
    Base = 1,
}

impl SchemaCursorSegment {
    fn to_byte(self) -> u8 {
        self as u8
    }

    fn from_byte(byte: u8) -> Option<Self> {
        const OVERLAY: u8 = SchemaCursorSegment::Overlay as u8;
        const BASE: u8 = SchemaCursorSegment::Base as u8;
        match byte {
            OVERLAY => Some(Self::Overlay),
            BASE => Some(Self::Base),
            _ => None,
        }
    }
}

fn encode_schema_cursor(
    scope: DeclScope<'_>,
    segment: SchemaCursorSegment,
    version: u32,
) -> Vec<u8> {
    let namespace = scope.namespace().as_bytes();
    let mut cursor = Vec::with_capacity(SCHEMA_CURSOR_HEADER_LEN + namespace.len());
    cursor.push(segment.to_byte());
    cursor.extend_from_slice(&scope.space_id());
    cursor.extend_from_slice(&version.to_le_bytes());
    cursor.extend_from_slice(namespace);
    cursor
}

fn decode_schema_cursor(
    scope: DeclScope<'_>,
    cursor: &[u8],
) -> Result<Option<(SchemaCursorSegment, u32)>, OpError> {
    if cursor.is_empty() {
        return Ok(None);
    }
    let resume_after = match cursor.split_first_chunk::<SCHEMA_CURSOR_HEADER_LEN>() {
        Some(([segment, space @ .., a, b, c, d], namespace))
            if *space == scope.space_id() && namespace == scope.namespace().as_bytes() =>
        {
            SchemaCursorSegment::from_byte(*segment)
                .map(|segment| (segment, u32::from_le_bytes([*a, *b, *c, *d])))
        }
        _ => None,
    };
    resume_after.map(Some).ok_or_else(|| OpError::InvalidField {
        field: "cursor".into(),
        expected: None,
        actual: None,
        reason: "malformed cursor or cursor for another schema scope".into(),
    })
}

fn caller_may_read_namespace(caller_name: &str, requested: &str) -> bool {
    requested == caller_name || requested == SYSTEM_SCHEMA_NAMESPACE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_cursor_binds_scope_and_refuses_truncation() {
        let scope = DeclScope::space("acme", [1; 16]);
        let segment = SchemaCursorSegment::Overlay;
        let cursor = encode_schema_cursor(scope, segment, 1);
        assert_eq!(
            decode_schema_cursor(scope, &cursor).unwrap(),
            Some((segment, 1))
        );
        assert!(decode_schema_cursor(scope, &cursor[..cursor.len() - 1]).is_err());
        assert!(decode_schema_cursor(DeclScope::space("acme", [2; 16]), &cursor).is_err());
    }
}
