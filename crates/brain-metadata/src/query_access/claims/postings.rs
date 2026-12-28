//! Retained claim memberships, written and reclaimed with their version images.

use brain_core::{MemoryId, StatementId};
use redb::{
    Range, ReadOnlyTable, ReadTransaction, ReadableTable, TableDefinition, TableError,
    WriteTransaction,
};

use crate::query_access::{ClaimEnd, IndexKey};
use crate::tables::space::space_key;
use crate::tables::statement::{decode_object, subject_kind_byte, StatementMetadata};
use crate::{RecordStamp, RowScope, VersionId, VersionStoreError};

type Scope = [u8; 20];
type Id = [u8; 16];
type Stamp = (u64, u64, u32);
type Key = (Scope, u8, Id, u32, Id, Stamp);
/// `(predicate, subject entity, object entity, stating entity)` of one claim version.
type Coordinates = (u32, Option<Id>, Option<Id>, Option<Id>);

const POSTINGS: TableDefinition<Key, ()> = TableDefinition::new("claim_version_postings");
const BY_VERSION: TableDefinition<(Scope, Id, Stamp), Coordinates> =
    TableDefinition::new("claim_posting_coordinates");

const SOURCES_BY_VERSION: TableDefinition<(Scope, Id, Stamp, Id), ()> =
    TableDefinition::new("claim_posting_sources");

// Discriminants of the ordered posting layout.
const PREDICATE: u8 = 0;
const SUBJECT: u8 = 1;
const OBJECT: u8 = 2;
const SOURCE: u8 = 3;
const STATED_BY: u8 = 4;
const MIN_ID: Id = [u8::MIN; 16];
const MAX_ID: Id = [u8::MAX; 16];
const MIN_STAMP: Stamp = (u64::MIN, u64::MIN, u32::MIN);
const MAX_STAMP: Stamp = (u64::MAX, u64::MAX, u32::MAX);

fn coordinates(scope: RowScope, id: StatementId, record: RecordStamp) -> (Scope, Id, Stamp) {
    let scope = space_key(scope.namespace_id, scope.space_id_bytes);
    let (lsn, ordinal) = record.wal_order();
    (scope, id.to_bytes(), (record.recorded_at(), lsn, ordinal))
}

fn keys(
    (scope, id, stamp): (Scope, Id, Stamp),
    (predicate, subject, object, stated_by): Coordinates,
) -> impl Iterator<Item = Key> {
    std::iter::once((scope, PREDICATE, MIN_ID, predicate, id, stamp))
        .chain(subject.map(|entity| (scope, SUBJECT, entity, predicate, id, stamp)))
        .chain(object.map(|entity| (scope, OBJECT, entity, predicate, id, stamp)))
        .chain(stated_by.map(|entity| (scope, STATED_BY, entity, predicate, id, stamp)))
}

pub fn insert(
    txn: &WriteTransaction,
    id: VersionId,
    claim: &StatementMetadata,
    sources: impl IntoIterator<Item = MemoryId>,
) -> Result<(), VersionStoreError> {
    let key = coordinates(id.scope(), claim.statement_id(), id.recorded_from());
    let dimensions = (
        claim.predicate_id,
        (claim.subject_kind == subject_kind_byte::ENTITY).then_some(claim.subject_entity_bytes),
        decode_object(&claim.object_blob)
            .ok_or(VersionStoreError::Corrupt("invalid statement object"))?
            .as_entity()
            .map(|entity| entity.to_bytes()),
        claim.stated_by_bytes,
    );
    txn.open_table(BY_VERSION)?.insert(key, dimensions)?;
    let mut postings = txn.open_table(POSTINGS)?;
    for posting in keys(key, dimensions) {
        postings.insert(posting, ())?;
    }
    let mut by_version = txn.open_table(SOURCES_BY_VERSION)?;
    let (scope, claim, stamp) = key;
    for memory in sources {
        let source = memory.to_be_bytes();
        by_version.insert((scope, claim, stamp, source), ())?;
        postings.insert((scope, SOURCE, source, u32::MIN, claim, stamp), ())?;
    }
    Ok(())
}

pub fn remove(
    txn: &WriteTransaction,
    scope: RowScope,
    id: StatementId,
    stamp: RecordStamp,
) -> Result<(), VersionStoreError> {
    let key = coordinates(scope, id, stamp);
    let mut by_version = txn.open_table(BY_VERSION)?;
    if let Some(value) = by_version.remove(key)? {
        let mut postings = txn.open_table(POSTINGS)?;
        for posting in keys(key, value.value()) {
            postings.remove(posting)?;
        }
    }
    let (scope, claim, stamp) = key;
    let mut by_version = txn.open_table(SOURCES_BY_VERSION)?;
    let mut postings = txn.open_table(POSTINGS)?;
    let bounds = (scope, claim, stamp, MIN_ID)..=(scope, claim, stamp, MAX_ID);
    for entry in by_version.extract_if(bounds, |_, _| true)? {
        let (key, _) = entry?;
        postings.remove((scope, SOURCE, key.value().3, u32::MIN, claim, stamp))?;
    }
    Ok(())
}

pub fn purge(txn: &WriteTransaction, scope: RowScope) -> Result<(), redb::Error> {
    let scope = space_key(scope.namespace_id, scope.space_id_bytes);
    txn.open_table(BY_VERSION)?.retain_in(
        (scope, MIN_ID, MIN_STAMP)..=(scope, MAX_ID, MAX_STAMP),
        |_, _| false,
    )?;
    txn.open_table(SOURCES_BY_VERSION)?.retain_in(
        (scope, MIN_ID, MIN_STAMP, MIN_ID)..=(scope, MAX_ID, MAX_STAMP, MAX_ID),
        |_, _| false,
    )?;
    txn.open_table(POSTINGS)?.retain_in(
        (scope, u8::MIN, MIN_ID, u32::MIN, MIN_ID, MIN_STAMP)
            ..=(scope, u8::MAX, MAX_ID, u32::MAX, MAX_ID, MAX_STAMP),
        |_, _| false,
    )?;
    Ok(())
}

pub fn materialize(txn: &WriteTransaction) -> Result<(), TableError> {
    txn.open_table(POSTINGS)?;
    txn.open_table(BY_VERSION)?;
    txn.open_table(SOURCES_BY_VERSION)?;
    Ok(())
}

pub fn require_layout(txn: &ReadTransaction) -> Result<(), TableError> {
    txn.open_table(POSTINGS)?;
    txn.open_table(BY_VERSION)?;
    txn.open_table(SOURCES_BY_VERSION)?;
    Ok(())
}

pub struct ClaimPostings(ReadOnlyTable<Key, ()>);

impl ClaimPostings {
    pub fn open(txn: &ReadTransaction) -> Result<Self, TableError> {
        Ok(Self(txn.open_table(POSTINGS)?))
    }

    /// The next-key runs of the exact range consumed by claim candidate reads.
    pub fn prefix_keys(
        &self,
        scope: RowScope,
        key: IndexKey,
    ) -> Result<impl Iterator<Item = Result<(u32, Id), redb::StorageError>> + '_, VersionStoreError>
    {
        let by_predicate = matches!(
            key,
            IndexKey::Claims
                | IndexKey::Endpoint {
                    predicate: None,
                    ..
                }
                | IndexKey::StatedBy {
                    predicate: None,
                    ..
                }
        );
        Ok(self
            .seek(scope, key)?
            .into_iter()
            .flatten()
            .map(move |entry| {
                let (_, _, _, predicate, claim, _) = entry?.0.value();
                Ok((predicate, if by_predicate { MIN_ID } else { claim }))
            }))
    }

    pub fn seek(
        &self,
        scope: RowScope,
        key: IndexKey,
    ) -> Result<Option<Range<'_, Key, ()>>, VersionStoreError> {
        let (kind, entity, predicate) = match key {
            IndexKey::Source(memory) => (SOURCE, memory.to_be_bytes(), None),
            IndexKey::Claims => (PREDICATE, MIN_ID, None),
            IndexKey::Predicate(predicate) => (PREDICATE, MIN_ID, Some(predicate)),
            IndexKey::Endpoint {
                end,
                entity,
                predicate,
            } => (
                match end {
                    ClaimEnd::Subject => SUBJECT,
                    ClaimEnd::Object => OBJECT,
                },
                entity.to_bytes(),
                predicate,
            ),
            IndexKey::StatedBy { entity, predicate } => (STATED_BY, entity.to_bytes(), predicate),
            _ => return Ok(None),
        };
        let scope = space_key(scope.namespace_id, scope.space_id_bytes);
        let lo = predicate.map_or(u32::MIN, |id| id.raw());
        let hi = predicate.map_or(u32::MAX, |id| id.raw());
        Ok(Some(self.0.range(
            (scope, kind, entity, lo, MIN_ID, MIN_STAMP)
                ..=(scope, kind, entity, hi, MAX_ID, MAX_STAMP),
        )?))
    }
}
