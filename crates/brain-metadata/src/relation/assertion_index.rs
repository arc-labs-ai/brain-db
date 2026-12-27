//! Scoped, directed endpoint indexes over assertion relations.

use std::ops::Bound::{Excluded, Included};

use brain_core::nodes::relation::GenericRelationSlot;
use brain_core::{EntityId, PredicateId, RelationId};
use redb::{ReadTransaction, StorageError, TableDefinition, TableError, WriteTransaction};

use crate::query_access::ScopedReadError;
use crate::space_stats::{IndexPrefix, PostingEnd, PrefixWriter};

use crate::tables::relation::RelationMetadata;
use crate::tables::scope::RowScope;

type Id = [u8; 16];
type Key<'a> = ((u32, Id), u8, Id, u32, u8, &'a str, Id);
const ENDPOINTS: TableDefinition<Key<'_>, ()> =
    TableDefinition::new("assertion_relation_endpoints");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AssertionEdgeEnd {
    From,
    To,
}

/// A directed endpoint and the prefix of its binding to seek.
#[derive(Clone, Copy)]
pub struct AssertionEdgeSeek<'a> {
    end: AssertionEdgeEnd,
    entity: EntityId,
    prefix: AssertionEdgePrefix<'a>,
}

#[derive(Clone, Copy)]
pub enum AssertionEdgePrefix<'a> {
    Endpoint,
    Predicate(PredicateId),
    Role(PredicateId, GenericRelationSlot),
    NamedRole(PredicateId, GenericRelationSlot, &'a str),
}

impl<'a> AssertionEdgeSeek<'a> {
    pub const fn new(
        end: AssertionEdgeEnd,
        entity: EntityId,
        prefix: AssertionEdgePrefix<'a>,
    ) -> Self {
        Self {
            end,
            entity,
            prefix,
        }
    }
}

/// Seek either a directed endpoint prefix or one posting per relation.
pub fn seek(
    txn: &ReadTransaction,
    scope: RowScope,
    endpoint: Option<AssertionEdgeSeek<'_>>,
) -> Result<impl Iterator<Item = Result<RelationId, StorageError>>, ScopedReadError> {
    let rows = match txn.open_table(ENDPOINTS) {
        Ok(table) => Some(table),
        Err(TableError::TableDoesNotExist(_)) => None,
        Err(error) => return Err(error.into()),
    };
    let owner = (scope.namespace_id, scope.space_id_bytes);
    let bounds = match endpoint {
        None => (
            Included((
                owner,
                AssertionEdgeEnd::From as u8,
                [0; 16],
                0,
                0,
                "",
                [0; 16],
            )),
            Excluded((
                owner,
                AssertionEdgeEnd::To as u8,
                [0; 16],
                0,
                0,
                "",
                [0; 16],
            )),
        ),
        Some(AssertionEdgeSeek {
            end,
            entity,
            prefix,
        }) => {
            let id = entity.to_bytes();
            let key = |predicate, slot, name, relation| {
                (owner, end as u8, id, predicate, slot, name, relation)
            };
            let end_of_entity = Excluded(key(u32::MAX, u8::MAX, "", [0; 16]));
            match prefix {
                AssertionEdgePrefix::Endpoint => (Included(key(0, 0, "", [0; 16])), end_of_entity),
                AssertionEdgePrefix::Predicate(predicate) => (
                    Included(key(predicate.raw(), 0, "", [0; 16])),
                    predicate
                        .raw()
                        .checked_add(1)
                        .map_or(end_of_entity, |past| Excluded(key(past, 0, "", [0; 16]))),
                ),
                AssertionEdgePrefix::Role(predicate, role) => (
                    Included(key(predicate.raw(), role.tag(), "", [0; 16])),
                    Excluded(key(predicate.raw(), role.tag() + 1, "", [0; 16])),
                ),
                AssertionEdgePrefix::NamedRole(predicate, role, name) => (
                    Included(key(predicate.raw(), role.tag(), name, [0; 16])),
                    Included(key(predicate.raw(), role.tag(), name, [u8::MAX; 16])),
                ),
            }
        }
    };
    let range = rows.map(|table| table.range_owned(bounds)).transpose()?;
    Ok(range
        .into_iter()
        .flatten()
        .map(|entry| entry.map(|(key, _)| RelationId::from_bytes(key.value().6))))
}

pub fn refile(
    txn: &WriteTransaction,
    id: Id,
    before: Option<&RelationMetadata>,
    after: Option<&RelationMetadata>,
) -> Result<(), StorageError> {
    let before = before.and_then(projection);
    let after = after.and_then(projection);
    if before == after {
        return Ok(());
    }
    let mut table = txn
        .open_table(ENDPOINTS)
        .map_err(crate::snapshot::version_storage_error)?;
    let mut counts = PrefixWriter::open(txn)?;
    for (projection, insert) in [(before, false), (after, true)] {
        let Some(projection) = projection else {
            continue;
        };
        for (end, count_end, entity, (slot, name)) in [
            (
                AssertionEdgeEnd::From,
                PostingEnd::Forward,
                projection.endpoints.0,
                projection.from_role,
            ),
            (
                AssertionEdgeEnd::To,
                PostingEnd::Reverse,
                projection.endpoints.1,
                projection.to_role,
            ),
        ] {
            let key = (
                projection.owner,
                end as u8,
                entity.to_bytes(),
                projection.predicate,
                *slot,
                name.as_deref().unwrap_or_default(),
                id,
            );
            let changed = if insert {
                table.insert(key, ())?.is_none()
            } else {
                table.remove(key)?.is_some()
            };
            if changed {
                counts.change(
                    RowScope::from_bytes(projection.owner.0, projection.owner.1),
                    IndexPrefix::AssertionEndpoint(
                        count_end,
                        Some((
                            entity.to_bytes(),
                            Some(PredicateId::from(projection.predicate)),
                        )),
                    ),
                    insert,
                )?;
            }
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
struct Projection<'a> {
    owner: (u32, Id),
    endpoints: (EntityId, EntityId),
    predicate: u32,
    from_role: &'a (u8, Option<String>),
    to_role: &'a (u8, Option<String>),
}

fn projection(row: &RelationMetadata) -> Option<Projection<'_>> {
    let (predicate, from_role, to_role) = row.assertion_roles()?;
    Some(Projection {
        owner: (row.namespace_id, row.space_id_bytes),
        endpoints: row.entity_endpoints()?,
        predicate,
        from_role,
        to_role,
    })
}
