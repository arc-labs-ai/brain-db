//! Filing claims into their holders' sets as the statement lifecycle moves
//! them.
//!
//! A claim is **filed** while it is a member claim: its subject is an entity
//! (the holder), it affirms its object, the source asserts it (a possible,
//! advised or wanted claim never is), it is not tombstoned, and the store
//! still believes it — current, superseded or contested, never withdrawn,
//! voided, unsupported or stale. Currency and validity are returned by a set
//! read, not filtered here, so an ended or displaced claim stays a member and
//! is marked when read.
//!
//! A filed claim supports one entry in each of its holder's sets:
//!
//! - its relation sense, with its object as the member;
//! - each class its object entity is tagged with, with the object as the
//!   member;
//! - when its object is an entity, the between set of that entity, with its
//!   relation sense as the member;
//! - when its object is an entity, that entity's converse set under its
//!   relation sense, with its subject as the member: the object holds the
//!   claim in the object role.
//!
//! Every statement row change goes through [`refile_statement`], called by
//! the statement row writer in the same write transaction, so supersession,
//! FORGET, merge rerouting, reclamation and purge keep the sets exact without
//! a path of their own. A class tag change goes through [`refile_class`],
//! called by the class tag writer, which refiles every claim about the tagged
//! entity and every occurrence whose theme it is.
//!
//! An event witness is filed by [`refile_occurrence`], called by the event
//! store as a witness is published, withdrawn or restored: each actor and
//! recipient of the occurrence holds it in its occurrence set under the
//! event's sense and under each class its theme is tagged with, and the
//! witness's claim supports that member. A restatement adds a claim under the
//! member it joins, so the count is unchanged.

use brain_core::nodes::{EventId, EventRole, OccurrenceStanding};
use brain_core::{EntityId, EntityTypeId, PredicateId, StatementId, StatementObject};
use redb::{ReadableTable, StorageError, TableError, WriteTransaction};
use smallvec::SmallVec;

use crate::statement::resolve::{currency_byte, modality_from_byte, polarity_byte};
use crate::tables::entity_class::{classes_of_entity, CLASSES_BY_ENTITY_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::set_members::{
    file_claim, unfile_claim, SetEntry, SetKey, SetMember, SET_MEMBERS_TABLE,
    SET_MEMBER_CLAIMS_TABLE,
};
use crate::tables::statement::{
    decode_object, object_index_bounds, OpenStatementRows, StatementMetadata,
    STATEMENTS_BY_OBJECT_ENTITY_TABLE,
};

/// A statement row whose object bytes do not decode.
#[derive(Debug, thiserror::Error)]
#[error("statement {:032x} holds an object that does not decode", u128::from_be_bytes(*statement))]
struct UndecodableObject {
    statement: [u8; 16],
}

/// The entries one filed claim supports, each in the sets of the holder it
/// is paired with. The inline capacity is layout only: a claim about an
/// entity of any number of classes files them all.
struct Filing {
    scope: RowScope,
    claim: StatementId,
    entries: SmallVec<[(EntityId, SetEntry); 4]>,
}

/// Whether `row` is a member claim.
fn is_member_claim(row: &StatementMetadata) -> bool {
    const ENTITY_SUBJECT: u8 = 0;
    row.subject_kind == ENTITY_SUBJECT
        && !row.is_tombstoned()
        && row.polarity == polarity_byte::AFFIRMED
        && modality_from_byte(row.modality).is_some_and(|modality| modality.is_asserted())
        && (row.superseded_by_bytes.is_some()
            || matches!(
                row.currency,
                currency_byte::CURRENT | currency_byte::SUPERSEDED | currency_byte::CONTESTED
            ))
}

/// Whether two images of one row file the same entries: the same holder,
/// relation sense and object, and the same membership.
fn files_alike(before: &StatementMetadata, after: &StatementMetadata) -> bool {
    let member = is_member_claim(before);
    member == is_member_claim(after)
        && (!member
            || (before.statement_id_bytes == after.statement_id_bytes
                && before.scope() == after.scope()
                && before.subject_entity_bytes == after.subject_entity_bytes
                && before.predicate_id == after.predicate_id
                && before.object_blob == after.object_blob))
}

fn table_error(error: TableError) -> StorageError {
    match error {
        TableError::Storage(error) => error,
        other => StorageError::Io(std::io::Error::other(other)),
    }
}

fn entry(key: SetKey, member: SetMember) -> SetEntry {
    SetEntry::new(key, member).expect("a filing pairs each key with its member kind")
}

/// The entries `row` supports, `None` when it is not a member claim.
fn filing(txn: &WriteTransaction, row: &StatementMetadata) -> Result<Option<Filing>, StorageError> {
    if !is_member_claim(row) {
        return Ok(None);
    }
    let object = decode_object(&row.object_blob).ok_or_else(|| {
        StorageError::Io(std::io::Error::other(UndecodableObject {
            statement: row.statement_id_bytes,
        }))
    })?;
    let scope = row.scope();
    let predicate = PredicateId::from(row.predicate_id);
    let holder = EntityId::from_bytes(row.subject_entity_bytes);
    let member = SetMember::of_object(&object);
    let mut entries = SmallVec::new();
    entries.push((holder, entry(SetKey::Relation(predicate), member)));
    if let StatementObject::Entity(value) = object {
        entries.push((
            holder,
            entry(SetKey::Between(value), SetMember::Relation(predicate)),
        ));
        entries.push((
            value,
            entry(SetKey::RelationOf(predicate), SetMember::Entity(holder)),
        ));
        let by_entity = txn
            .open_table(CLASSES_BY_ENTITY_TABLE)
            .map_err(table_error)?;
        for class in classes_of_entity(&by_entity, scope, value, usize::MAX)? {
            entries.push((holder, entry(SetKey::Class(class), member)));
        }
    }
    Ok(Some(Filing {
        scope,
        claim: StatementId::from_bytes(row.statement_id_bytes),
        entries,
    }))
}

/// Refile one statement row's claim after its row changed from `before` to
/// `after` (`None` for a row that did not exist or no longer does): withdraw
/// it from every entry it no longer supports and file it under every entry it
/// supports now.
pub fn refile_statement(
    txn: &WriteTransaction,
    before: Option<&StatementMetadata>,
    after: Option<&StatementMetadata>,
) -> Result<(), StorageError> {
    if let (Some(before), Some(after)) = (before, after) {
        if files_alike(before, after) {
            return Ok(());
        }
    }
    let old = before.map(|row| filing(txn, row)).transpose()?.flatten();
    let new = after.map(|row| filing(txn, row)).transpose()?.flatten();
    if old.is_none() && new.is_none() {
        return Ok(());
    }
    let mut members = txn.open_table(SET_MEMBERS_TABLE).map_err(table_error)?;
    let mut claims = txn
        .open_table(SET_MEMBER_CLAIMS_TABLE)
        .map_err(table_error)?;
    if let Some(old) = &old {
        for (holder, entry) in &old.entries {
            let kept = new.as_ref().is_some_and(|new| {
                new.scope == old.scope && new.entries.contains(&(*holder, *entry))
            });
            if !kept {
                unfile_claim(
                    &mut members,
                    &mut claims,
                    old.scope,
                    *holder,
                    *entry,
                    old.claim,
                )?;
            }
        }
    }
    if let Some(new) = &new {
        for (holder, entry) in &new.entries {
            file_claim(
                &mut members,
                &mut claims,
                new.scope,
                *holder,
                *entry,
                new.claim,
            )?;
        }
    }
    Ok(())
}

/// Refile every claim about `entity` in `scope` after `class` was tagged on it
/// (`tagged`) or removed from it: each member claim whose object is `entity`
/// joins or leaves its holder's `class` set. Costs one object-index range and
/// one primary read per claim about `entity`.
pub fn refile_class(
    txn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    class: EntityTypeId,
    tagged: bool,
) -> Result<(), StorageError> {
    crate::space_occurrence::refile_theme_class(txn, scope, entity, class, tagged)?;
    let claims_about: Vec<[u8; 16]> = {
        let by_object = txn
            .open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)
            .map_err(table_error)?;
        let (low, high) = object_index_bounds(scope, entity.to_bytes(), None);
        let mut ids = Vec::new();
        for row in by_object.range(low..=high)? {
            ids.push(row?.1.value());
        }
        ids
    };
    if claims_about.is_empty() {
        return Ok(());
    }
    let mut holders = Vec::with_capacity(claims_about.len());
    {
        let rows = txn.open_statement_rows().map_err(table_error)?;
        for id in claims_about {
            let Some(row) = rows.get(id)?.map(|row| row.value()) else {
                continue;
            };
            if row.scope() == scope && is_member_claim(&row) {
                holders.push((
                    EntityId::from_bytes(row.subject_entity_bytes),
                    StatementId::from_bytes(id),
                ));
            }
        }
    }
    let class_entry = entry(SetKey::Class(class), SetMember::Entity(entity));
    let mut members = txn.open_table(SET_MEMBERS_TABLE).map_err(table_error)?;
    let mut claims = txn
        .open_table(SET_MEMBER_CLAIMS_TABLE)
        .map_err(table_error)?;
    for (holder, claim) in holders {
        if tagged {
            file_claim(&mut members, &mut claims, scope, holder, class_entry, claim)?;
        } else {
            unfile_claim(&mut members, &mut claims, scope, holder, class_entry, claim)?;
        }
    }
    Ok(())
}

/// One witness of an occurrence, as its holders' occurrence sets file it.
#[derive(Clone, Copy, Debug)]
pub struct OccurrenceWitness<'a> {
    pub scope: RowScope,
    pub event: EventId,
    pub sense: PredicateId,
    /// The claim the witness tells.
    pub claim: StatementId,
    pub participants: &'a [(EntityId, EventRole)],
    pub standing: OccurrenceStanding,
    pub possibly_restated: bool,
}

impl OccurrenceWitness<'_> {
    /// The occurrence's holders: its actors and recipients.
    fn holders(&self) -> impl Iterator<Item = EntityId> + '_ {
        let mut prior = None;
        self.participants.iter().filter_map(move |&(entity, role)| {
            let holds = matches!(role, EventRole::Actor | EventRole::Recipient);
            (holds && prior.replace(entity) != Some(entity)).then_some(entity)
        })
    }

    fn themes(&self) -> impl Iterator<Item = EntityId> + '_ {
        self.participants
            .iter()
            .filter(|&&(_, role)| role == EventRole::Theme)
            .map(|&(entity, _)| entity)
    }

    /// The members the witness supports in an occurrence set.
    fn members(&self) -> SmallVec<[SetMember; 2]> {
        match self.standing {
            OccurrenceStanding::Member if self.possibly_restated => smallvec::smallvec![
                SetMember::Event(self.event),
                SetMember::PossiblyRestated(self.event)
            ],
            OccurrenceStanding::Member => smallvec::smallvec![SetMember::Event(self.event)],
            OccurrenceStanding::OpenEnded => smallvec::smallvec![SetMember::OpenEnded(self.event)],
            OccurrenceStanding::None => SmallVec::new(),
        }
    }

    fn file(
        &self,
        members: &mut redb::Table<'_, crate::tables::set_members::SetMemberKey, u32>,
        claims: &mut redb::Table<'_, crate::tables::set_members::SetClaimKey, ()>,
        keys: &[SetKey],
        filed: bool,
    ) -> Result<(), StorageError> {
        let holders: SmallVec<[EntityId; 2]> = self.holders().collect();
        for member in self.members() {
            for &key in keys {
                for &holder in &holders {
                    let entry = entry(key, member);
                    if filed {
                        file_claim(members, claims, self.scope, holder, entry, self.claim)?;
                    } else {
                        unfile_claim(members, claims, self.scope, holder, entry, self.claim)?;
                    }
                }
            }
        }
        Ok(())
    }
}

/// File `witness` into its holders' occurrence sets (`filed`) or withdraw it:
/// under the event's sense, and under each class its themes are tagged with.
pub fn refile_occurrence(
    txn: &WriteTransaction,
    witness: &OccurrenceWitness<'_>,
    filed: bool,
) -> Result<(), StorageError> {
    if witness.members().is_empty() || witness.holders().next().is_none() {
        return Ok(());
    }
    let mut keys: SmallVec<[SetKey; 4]> = smallvec::smallvec![SetKey::Occurrences(witness.sense)];
    {
        let by_entity = txn
            .open_table(CLASSES_BY_ENTITY_TABLE)
            .map_err(table_error)?;
        for theme in witness.themes() {
            for class in classes_of_entity(&by_entity, witness.scope, theme, usize::MAX)? {
                let key = SetKey::OccurrencesOfClass(class);
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
    }
    let mut members = txn.open_table(SET_MEMBERS_TABLE).map_err(table_error)?;
    let mut claims = txn
        .open_table(SET_MEMBER_CLAIMS_TABLE)
        .map_err(table_error)?;
    witness.file(&mut members, &mut claims, &keys, filed)
}

/// File `witness`, whose theme was just tagged with `class` (`tagged`) or had
/// it removed, into or out of its holders' occurrence sets under `class`.
pub fn refile_occurrence_class(
    txn: &WriteTransaction,
    witness: &OccurrenceWitness<'_>,
    class: EntityTypeId,
    tagged: bool,
) -> Result<(), StorageError> {
    let mut members = txn.open_table(SET_MEMBERS_TABLE).map_err(table_error)?;
    let mut claims = txn
        .open_table(SET_MEMBER_CLAIMS_TABLE)
        .map_err(table_error)?;
    witness.file(
        &mut members,
        &mut claims,
        &[SetKey::OccurrencesOfClass(class)],
        tagged,
    )
}

/// Erase every set row of `scope` and return the member rows erased.
pub fn purge_sets(txn: &WriteTransaction, scope: RowScope) -> Result<u64, StorageError> {
    let mut members = txn.open_table(SET_MEMBERS_TABLE).map_err(table_error)?;
    let mut claims = txn
        .open_table(SET_MEMBER_CLAIMS_TABLE)
        .map_err(table_error)?;
    crate::tables::set_members::purge_scope(&mut members, &mut claims, scope)
}
