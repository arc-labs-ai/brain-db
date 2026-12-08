//! The tables holding each space's active schema.
//!
//! `__space_schemas`: key `(namespace u32, space [u8; 16])`, value
//! `TAG | version u32 | entity types | predicates | relation types`, each
//! category a `u16` count of entries. A name is a `u16` length and its UTF-8
//! bytes; a predicate adds its cardinality, volatile and kind bytes; a
//! relation type adds its two endpoints, an empty one meaning any type.
//!
//! `__space_schema_predicates`: key `(namespace u32, space [u8; 16], qname)`,
//! value `[cardinality, volatile, kind]`, one row per predicate of the active
//! schema, so a claim's predicate is looked up without decoding the schema.

use brain_core::StatementKind;
use redb::{ReadableTable, TableDefinition, WriteTransaction};

use super::decl::{
    PredicateCardinality, PredicateDecl, QualifiedName, RelationTypeDecl, SpaceSchemaDecls,
};
use super::{SpaceSchemaCorruption, SpaceSchemaError};
use crate::tables::scope::RowScope;

pub const SCHEMAS: TableDefinition<(u32, [u8; 16]), &[u8]> =
    TableDefinition::new("__space_schemas");
pub const PREDICATES: TableDefinition<(u32, [u8; 16], &str), [u8; 3]> =
    TableDefinition::new("__space_schema_predicates");

const TAG: [u8; 4] = *b"BSSC";
const SINGLE: u8 = 1;
const MULTI: u8 = 2;
/// The kind byte for a predicate that admits every kind; a constrained one
/// stores its kind byte plus one.
const ANY_KIND: u8 = 0;

/// A space's schema as of its latest version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveSpaceSchema {
    version: u32,
    decls: SpaceSchemaDecls,
}

impl ActiveSpaceSchema {
    #[must_use]
    pub fn version(&self) -> u32 {
        self.version
    }
    #[must_use]
    pub fn decls(&self) -> &SpaceSchemaDecls {
        &self.decls
    }
}

/// Creates both tables in `wtxn`.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(SCHEMAS)?;
    wtxn.open_table(PREDICATES)?;
    Ok(())
}

fn key(scope: RowScope) -> (u32, [u8; 16]) {
    (scope.namespace_id, scope.space_id_bytes)
}

/// The active schema stored in `table` for `scope`.
pub fn read<T>(table: &T, scope: RowScope) -> Result<Option<ActiveSpaceSchema>, SpaceSchemaError>
where
    T: ReadableTable<(u32, [u8; 16]), &'static [u8]>,
{
    table
        .get(&key(scope))?
        .map(|row| decode(row.value()).ok_or(SpaceSchemaCorruption::SchemaEncoding.into()))
        .transpose()
}

/// The stored predicate row for `qname` in `scope`, decoded.
pub fn predicate<T>(
    table: &T,
    scope: RowScope,
    qname: &str,
) -> Result<Option<(PredicateCardinality, bool)>, SpaceSchemaError>
where
    T: ReadableTable<(u32, [u8; 16], &'static str), [u8; 3]>,
{
    let Some(row) = table.get(&(scope.namespace_id, scope.space_id_bytes, qname))? else {
        return Ok(None);
    };
    let [cardinality, volatile, _kind] = row.value();
    let cardinality =
        cardinality_from_u8(cardinality).ok_or(SpaceSchemaCorruption::SchemaEncoding)?;
    let volatile = flag_from_u8(volatile).ok_or(SpaceSchemaCorruption::SchemaEncoding)?;
    Ok(Some((cardinality, volatile)))
}

/// Replaces `scope`'s active schema with `next` at `version`, replacing its
/// predicate rows with `next`'s.
pub fn write(
    wtxn: &WriteTransaction,
    scope: RowScope,
    prior: Option<&SpaceSchemaDecls>,
    version: u32,
    next: &SpaceSchemaDecls,
) -> Result<(), SpaceSchemaError> {
    let (namespace, space) = key(scope);
    {
        let mut predicates = wtxn.open_table(PREDICATES)?;
        for decl in prior.into_iter().flat_map(SpaceSchemaDecls::predicates) {
            predicates.remove(&(namespace, space, decl.name().as_str()))?;
        }
        for decl in next.predicates() {
            predicates.insert(
                &(namespace, space, decl.name().as_str()),
                predicate_row(decl),
            )?;
        }
    }
    let mut schemas = wtxn.open_table(SCHEMAS)?;
    schemas.insert(&(namespace, space), encode(version, next).as_slice())?;
    Ok(())
}

fn predicate_row(decl: &PredicateDecl) -> [u8; 3] {
    [
        match decl.cardinality() {
            PredicateCardinality::Single => SINGLE,
            PredicateCardinality::Multi => MULTI,
        },
        u8::from(decl.volatile()),
        decl.kind().map_or(ANY_KIND, |kind| kind.as_u8() + 1),
    ]
}

fn cardinality_from_u8(byte: u8) -> Option<PredicateCardinality> {
    match byte {
        SINGLE => Some(PredicateCardinality::Single),
        MULTI => Some(PredicateCardinality::Multi),
        _ => None,
    }
}

fn flag_from_u8(byte: u8) -> Option<bool> {
    match byte {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    }
}

fn kind_from_u8(byte: u8) -> Option<Option<StatementKind>> {
    match byte {
        ANY_KIND => Some(None),
        // A stored kind is a built-in one, byte 0..=5 plus one.
        1..=6 => Some(Some(StatementKind::from_u8(byte - 1))),
        _ => None,
    }
}

fn encode(version: u32, decls: &SpaceSchemaDecls) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&TAG);
    bytes.extend_from_slice(&version.to_be_bytes());
    let count = |n: usize| u16::try_from(n).expect("category bounds fit u16");
    bytes.extend_from_slice(&count(decls.entity_types().count()).to_be_bytes());
    for name in decls.entity_types() {
        put_name(&mut bytes, name.as_str());
    }
    bytes.extend_from_slice(&count(decls.predicates().count()).to_be_bytes());
    for decl in decls.predicates() {
        put_name(&mut bytes, decl.name().as_str());
        bytes.extend_from_slice(&predicate_row(decl));
    }
    bytes.extend_from_slice(&count(decls.relation_types().count()).to_be_bytes());
    for decl in decls.relation_types() {
        put_name(&mut bytes, decl.name().as_str());
        put_name(&mut bytes, decl.from().unwrap_or(""));
        put_name(&mut bytes, decl.to().unwrap_or(""));
    }
    bytes
}

fn put_name(bytes: &mut Vec<u8>, name: &str) {
    let len = u16::try_from(name.len()).expect("validated names fit u16");
    bytes.extend_from_slice(&len.to_be_bytes());
    bytes.extend_from_slice(name.as_bytes());
}

/// Decodes a stored schema, re-validating every declaration; `None` when any
/// byte is out of place.
fn decode(bytes: &[u8]) -> Option<ActiveSpaceSchema> {
    let mut reader = Reader(bytes);
    if reader.take(4)? != TAG {
        return None;
    }
    let version = u32::from_be_bytes(reader.take(4)?.try_into().ok()?);
    let mut entity_types = Vec::new();
    for _ in 0..reader.u16()? {
        entity_types.push(QualifiedName::new(reader.name()?).ok()?);
    }
    let mut predicates = Vec::new();
    for _ in 0..reader.u16()? {
        let name = QualifiedName::new(reader.name()?).ok()?;
        let [cardinality, volatile, kind]: [u8; 3] = reader.take(3)?.try_into().ok()?;
        predicates.push(
            PredicateDecl::new(
                name,
                cardinality_from_u8(cardinality)?,
                flag_from_u8(volatile)?,
                kind_from_u8(kind)?,
            )
            .ok()?,
        );
    }
    let mut relation_types = Vec::new();
    for _ in 0..reader.u16()? {
        let name = QualifiedName::new(reader.name()?).ok()?;
        let endpoint = |name: &str| (!name.is_empty()).then(|| name.to_owned());
        let from = endpoint(reader.name()?);
        let to = endpoint(reader.name()?);
        relation_types.push(RelationTypeDecl::new(name, from.as_deref(), to.as_deref()).ok()?);
    }
    if !reader.0.is_empty() || version == 0 {
        return None;
    }
    let decls = SpaceSchemaDecls::new(entity_types, predicates, relation_types).ok()?;
    Some(ActiveSpaceSchema { version, decls })
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(head)
    }

    fn u16(&mut self) -> Option<u16> {
        Some(u16::from_be_bytes(self.take(2)?.try_into().ok()?))
    }

    fn name(&mut self) -> Option<&'a str> {
        let len = usize::from(self.u16()?);
        std::str::from_utf8(self.take(len)?).ok()
    }
}
