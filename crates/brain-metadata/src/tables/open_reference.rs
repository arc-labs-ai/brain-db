//! Open-reference keys — the identity keys an open entity is waiting on.
//!
//! - [`OPEN_REFERENCE_KEYS_TABLE`]           — key → open entity, read when
//!   identity arrives.
//! - [`OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE`] — open entity → its keys, read
//!   when the open entity is retired.
//! - [`OPEN_REFERENCE_AMBIGUITY_TABLE`]      — open entity → each confirmed
//!   entity it awaits review with, read when review settles a proposal.
//!
//! An open entity is the holder of facts whose referring role nothing has
//! resolved yet. Each of its keys is a keyed tag under the space key, never
//! text, and carries no entity type: an open entity matches whatever type the
//! arriving identity has. Every key leads with `(namespace_id,
//! space_id_bytes)`, so a range for one space never reads another's rows.

use redb::{TableDefinition, TableError, WriteTransaction};

use crate::tables::entity_mention::NameTag;

/// `(namespace_id, space_id_bytes, key kind, tag, open EntityId)`.
pub type OpenReferenceKeyRow = (u32, [u8; 16], u8, NameTag, [u8; 16]);

/// `(namespace_id, space_id_bytes, open EntityId, key kind, tag)`.
pub type OpenReferenceByEntityRow = (u32, [u8; 16], [u8; 16], u8, NameTag);

/// Multi-valued: one key may be held by several open entities, and each is
/// one row. A lookup for one key reads only that key's rows.
pub const OPEN_REFERENCE_KEYS_TABLE: TableDefinition<'static, OpenReferenceKeyRow, ()> =
    TableDefinition::new("open_reference_keys");

/// The reverse of [`OPEN_REFERENCE_KEYS_TABLE`], row for row, so retiring an
/// open entity reads its own keys and nothing else.
pub const OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE: TableDefinition<
    'static,
    OpenReferenceByEntityRow,
    (),
> = TableDefinition::new("open_reference_keys_by_entity");

/// `(namespace_id, space_id_bytes, open EntityId, candidate EntityId)`.
pub type OpenReferenceAmbiguityRow = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// One row per pending review proposal of an open entity with a confirmed
/// entity that holds its key. An open entity with at least one row is one
/// ambiguous reference of the space; its last row removed settles it.
pub const OPEN_REFERENCE_AMBIGUITY_TABLE: TableDefinition<'static, OpenReferenceAmbiguityRow, ()> =
    TableDefinition::new("open_reference_ambiguity");

/// Create the tables so a reader of a fresh store finds them.
///
/// # Errors
/// The storage error redb reports.
pub fn materialize(wtxn: &WriteTransaction) -> Result<(), TableError> {
    drop(wtxn.open_table(OPEN_REFERENCE_KEYS_TABLE)?);
    drop(wtxn.open_table(OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE)?);
    drop(wtxn.open_table(OPEN_REFERENCE_AMBIGUITY_TABLE)?);
    Ok(())
}
