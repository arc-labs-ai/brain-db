//! Atomic storage of the exact-space user overlay and authored-claim predicate rows.

use std::io::{self, Write};
use std::sync::Arc;

use brain_core::nodes::assertion_derivation::SchemaViewLimits;
use brain_core::StatementKind;
use brain_protocol::schema::ast::SchemaItem;
use brain_storage::wal::payload::MAX_SPACE_SCHEMA_BODY;
use redb::{ReadableTable, TableDefinition, WriteTransaction};
use serde::{de::DeserializeOwned, Serialize};

use super::decl::{
    PredicateCardinality, PredicateDecl, QualifiedName, SpaceSchemaDecls, MAX_SPACE_ENTITY_TYPES,
    MAX_SPACE_LABEL_GROUPS, MAX_SPACE_PREDICATES, MAX_SPACE_RELATION_TYPES,
};
use super::{ActiveSchemaSnapshot, SpaceSchemaCorruption, SpaceSchemaError, SpaceSchemaInvalid};
use crate::schema::declared::{ActiveVocabulary, DeclaredSchemaIds, VocabularyError};
use crate::tables::scope::RowScope;

pub const SCHEMAS: TableDefinition<(u32, [u8; 16]), &[u8]> =
    TableDefinition::new("__space_schemas");
pub const PREDICATES: TableDefinition<(u32, [u8; 16], &str), [u8; 3]> =
    TableDefinition::new("__space_schema_predicates");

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

impl ActiveSchemaSnapshot {
    /// Builds the shared worker and admission index before publishing this snapshot.
    pub fn compile_vocabulary(
        &self,
        ids: &DeclaredSchemaIds,
        limits: SchemaViewLimits,
    ) -> Result<Arc<ActiveVocabulary>, VocabularyError> {
        ActiveVocabulary::from_snapshot(self, ids, limits).map(Arc::new)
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

/// One declared predicate as its row in [`PREDICATES`] stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredicateRow {
    pub cardinality: PredicateCardinality,
    pub volatile: bool,
    /// The one kind the predicate's claims must have; `None` admits every kind.
    pub kind: Option<StatementKind>,
}

/// The stored predicate row for `qname` in `scope`, decoded.
pub fn predicate<T>(
    table: &T,
    scope: RowScope,
    qname: &str,
) -> Result<Option<PredicateRow>, SpaceSchemaError>
where
    T: ReadableTable<(u32, [u8; 16], &'static str), [u8; 3]>,
{
    let Some(row) = table.get(&(scope.namespace_id, scope.space_id_bytes, qname))? else {
        return Ok(None);
    };
    let [cardinality, volatile, kind] = row.value();
    let corrupt = || SpaceSchemaCorruption::SchemaEncoding;
    Ok(Some(PredicateRow {
        cardinality: cardinality_from_u8(cardinality).ok_or_else(corrupt)?,
        volatile: flag_from_u8(volatile).ok_or_else(corrupt)?,
        kind: kind_from_u8(kind).ok_or_else(corrupt)?,
    }))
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
    let encoded = encode(version, next)?;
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
    schemas.insert(&(namespace, space), encoded.as_slice())?;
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

fn encode(version: u32, decls: &SpaceSchemaDecls) -> Result<Vec<u8>, SpaceSchemaInvalid> {
    let mut bytes = version.to_le_bytes().to_vec();
    put_decls(&mut bytes, decls)?;
    Ok(bytes)
}

/// Appends the four typed declaration categories in qualified-key order.
pub fn put_decls(bytes: &mut Vec<u8>, decls: &SpaceSchemaDecls) -> Result<(), SpaceSchemaInvalid> {
    decls.validate_bounds()?;
    let mut output = OverlayWriter(bytes);
    output.category(decls.entity_definitions())?;
    output.category(decls.label_groups())?;
    output.category(
        decls
            .predicates()
            .map(|decl| (decl.name(), decl.definition())),
    )?;
    output.category(
        decls
            .relation_types()
            .map(|decl| (decl.name(), decl.definition())),
    )?;
    Ok(())
}

struct OverlayWriter<'a>(&'a mut Vec<u8>);

impl OverlayWriter<'_> {
    fn category<'a, T: Serialize + 'a>(
        &mut self,
        entries: impl ExactSizeIterator<Item = (&'a QualifiedName, &'a T)>,
    ) -> Result<(), SpaceSchemaInvalid> {
        self.write_all(&(entries.len() as u32).to_le_bytes())
            .map_err(|_| overlay_limit())?;
        for (name, definition) in entries {
            self.write_all(&(name.as_str().len() as u16).to_le_bytes())
                .map_err(|_| overlay_limit())?;
            self.write_all(name.as_str().as_bytes())
                .map_err(|_| overlay_limit())?;
            let length_at = self.0.len();
            self.write_all(&[0; 4]).map_err(|_| overlay_limit())?;
            let payload_at = self.0.len();
            serde_json::to_writer(&mut *self, definition).map_err(|error| {
                if error.is_io() {
                    overlay_limit()
                } else {
                    SpaceSchemaInvalid::Name {
                        name: name.to_string(),
                        reason: format!("cannot be encoded: {error}"),
                    }
                }
            })?;
            let length = (self.0.len() - payload_at) as u32;
            self.0[length_at..payload_at].copy_from_slice(&length.to_le_bytes());
        }
        Ok(())
    }
}

fn overlay_limit() -> SpaceSchemaInvalid {
    SpaceSchemaInvalid::TooMany {
        kind: "encoded schema bytes",
        limit: MAX_SPACE_SCHEMA_BODY,
    }
}

impl Write for OverlayWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_SPACE_SCHEMA_BODY.saturating_sub(self.0.len()) {
            return Err(io::Error::other("schema body exceeds its byte limit"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

pub fn put_name(bytes: &mut Vec<u8>, name: &str) -> Result<(), SpaceSchemaInvalid> {
    let len = u16::try_from(name.len()).expect("validated names fit u16");
    let mut writer = OverlayWriter(bytes);
    writer
        .write_all(&len.to_le_bytes())
        .map_err(|_| overlay_limit())?;
    writer
        .write_all(name.as_bytes())
        .map_err(|_| overlay_limit())
}

fn decode(bytes: &[u8]) -> Option<ActiveSpaceSchema> {
    let mut reader = Reader::new(bytes);
    let version = reader.u32()?;
    let decls = read_decls(&mut reader)?;
    if !reader.is_empty() || version == 0 {
        return None;
    }
    Some(ActiveSpaceSchema { version, decls })
}

pub fn read_decls(reader: &mut Reader<'_>) -> Option<SpaceSchemaDecls> {
    if reader.0.len() > MAX_SPACE_SCHEMA_BODY {
        return None;
    }
    let mut decls = SpaceSchemaDecls::default();
    reader.declarations(MAX_SPACE_ENTITY_TYPES, &mut decls, SchemaItem::EntityType)?;
    reader.declarations(
        MAX_SPACE_LABEL_GROUPS,
        &mut decls,
        SchemaItem::DetectionLabelGroup,
    )?;
    reader.declarations(MAX_SPACE_PREDICATES, &mut decls, SchemaItem::Predicate)?;
    reader.declarations(
        MAX_SPACE_RELATION_TYPES,
        &mut decls,
        SchemaItem::RelationType,
    )?;
    Some(decls)
}

pub struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    #[must_use]
    pub fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(head)
    }

    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Option<u16> {
        Some(u16::from_le_bytes(self.take(2)?.try_into().ok()?))
    }

    pub fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    pub fn name(&mut self) -> Option<&'a str> {
        let len = usize::from(self.u16()?);
        std::str::from_utf8(self.take(len)?).ok()
    }

    fn declarations<T: DeserializeOwned>(
        &mut self,
        limit: usize,
        decls: &mut SpaceSchemaDecls,
        item: impl Fn(T) -> SchemaItem,
    ) -> Option<()> {
        let count = self.u32()? as usize;
        if count > limit {
            return None;
        }
        for _ in 0..count {
            let name = QualifiedName::new(self.name()?).ok()?;
            let len = self.u32()? as usize;
            let definition = serde_json::from_slice(self.take(len)?).ok()?;
            decls.insert(name, item(definition)).ok()?;
        }
        Some(())
    }
}
