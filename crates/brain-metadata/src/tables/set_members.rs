//! Set membership — what one holder has under one key, one row per member.
//!
//! A **set** is the distinct values a holder entity has under one [`SetKey`]:
//!
//! - [`SetKey::Relation`] — the values of the holder's claims under one
//!   relation sense;
//! - [`SetKey::Class`] — the value entities of the holder's claims that are
//!   tagged with one class;
//! - [`SetKey::Between`] — the relation senses the holder has with one value
//!   entity;
//! - [`SetKey::Occurrences`] — the occurrences of one event sense the holder
//!   took part in, one member per occurrence however often it was told;
//! - [`SetKey::OccurrencesOfClass`] — the holder's occurrences whose theme is
//!   tagged with one class.
//!
//! An occurrence set also lists, apart from its occurrences, the repeating
//! happenings told under it ([`SetMember::OpenEnded`]) and the occurrences
//! only their telling keeps apart from an earlier one
//! ([`SetMember::PossiblyRestated`]); its claims are the witnesses telling
//! each member.
//!
//! Two tables hold a set:
//!
//! - [`SET_MEMBERS_TABLE`] has one row per `(holder, key, member)`, valued
//!   with the number of the holder's claims that support it. One set is one
//!   contiguous range ordered by member, so reading it costs O(log n + k) for
//!   k members, its length is the exact member count, and two sets of one
//!   holder intersect by a merge-join on the member.
//! - [`SET_MEMBER_CLAIMS_TABLE`] has one row per supporting claim, so a
//!   member's claims are one range and the support count stays exact when a
//!   claim leaves.
//!
//! A member row exists exactly while at least one claim row supports it:
//! [`file_claim`] and [`unfile_claim`] are the only writers of either table
//! and change both in the caller's write transaction. Filing a claim that is
//! already filed, or unfiling one that is not, changes nothing.
//!
//! Every key leads with `(namespace_id, space)`, so a range never crosses a
//! space. A member row's key is 58 fixed bytes (4 namespace + 16 space + 16
//! holder + 1 key kind + 21 key and member) and its value 4; a claim row's key
//! adds the 16-byte statement id, 74 bytes, with an empty value.

use brain_core::nodes::EventId;
use brain_core::{
    EntityId, EntityTypeId, PredicateId, StatementId, StatementObject, StatementValue,
};
use redb::{ReadableTable, Table, TableDefinition};

use crate::tables::scope::RowScope;

/// The key part and member part of a set row.
pub type SetTail = [u8; 21];

/// `(namespace_id, space, holder, key kind, key and member)`.
pub type SetMemberKey = (u32, [u8; 16], [u8; 16], u8, SetTail);

/// `(namespace_id, space, holder, key kind, key and member, statement)`.
pub type SetClaimKey = (u32, [u8; 16], [u8; 16], u8, SetTail, [u8; 16]);

/// One row per member of every holder's sets, valued with its supporting
/// claim count.
pub const SET_MEMBERS_TABLE: TableDefinition<'static, SetMemberKey, u32> =
    TableDefinition::new("set_members");

/// One row per claim supporting a member.
pub const SET_MEMBER_CLAIMS_TABLE: TableDefinition<'static, SetClaimKey, ()> =
    TableDefinition::new("set_member_claims");

const KIND_RELATION: u8 = 0;
const KIND_CLASS: u8 = 1;
const KIND_BETWEEN: u8 = 2;
const KIND_OCCURRENCES: u8 = 3;
const KIND_OCCURRENCES_OF_CLASS: u8 = 4;

const MEMBER_ENTITY: u8 = 0;
const MEMBER_VALUE: u8 = 1;
const MEMBER_EVENT: u8 = 2;
const MEMBER_OPEN_ENDED: u8 = 3;
const MEMBER_POSSIBLY_RESTATED: u8 = 4;

/// What a set gathers a holder's claims under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SetKey {
    /// The values of the holder's claims under one relation sense.
    Relation(PredicateId),
    /// The holder's value entities tagged with one class.
    Class(EntityTypeId),
    /// The relation senses the holder has with one value entity.
    Between(EntityId),
    /// The occurrences of one event sense the holder took part in.
    Occurrences(PredicateId),
    /// The holder's occurrences whose theme is tagged with one class.
    OccurrencesOfClass(EntityTypeId),
}

impl SetKey {
    const fn kind(self) -> u8 {
        match self {
            Self::Relation(_) => KIND_RELATION,
            Self::Class(_) => KIND_CLASS,
            Self::Between(_) => KIND_BETWEEN,
            Self::Occurrences(_) => KIND_OCCURRENCES,
            Self::OccurrencesOfClass(_) => KIND_OCCURRENCES_OF_CLASS,
        }
    }

    /// The bytes of the tail every member of this set shares.
    fn prefix(self) -> ([u8; 16], usize) {
        let mut bytes = [0u8; 16];
        match self {
            Self::Relation(predicate) | Self::Occurrences(predicate) => {
                bytes[..4].copy_from_slice(&predicate.raw().to_be_bytes());
                (bytes, 4)
            }
            Self::Class(class) | Self::OccurrencesOfClass(class) => {
                bytes[..4].copy_from_slice(&class.raw().to_be_bytes());
                (bytes, 4)
            }
            Self::Between(object) => (object.to_bytes(), 16),
        }
    }

    /// Whether `member` can belong to a set under this key: a relation or
    /// class set gathers values, a between set gathers relation senses, an
    /// occurrence set gathers events.
    const fn admits(self, member: SetMember) -> bool {
        matches!(
            (self, member),
            (
                Self::Relation(_) | Self::Class(_),
                SetMember::Entity(_) | SetMember::Value(_)
            ) | (Self::Between(_), SetMember::Relation(_))
                | (
                    Self::Occurrences(_) | Self::OccurrencesOfClass(_),
                    SetMember::Event(_) | SetMember::OpenEnded(_) | SetMember::PossiblyRestated(_)
                )
        )
    }
}

/// The identity of a literal value: its text with case folded and runs of
/// whitespace collapsed, or the exact encoding of any other value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueDigest([u8; 16]);

impl ValueDigest {
    /// The digest of a claim's object when it is not an entity. Two texts
    /// that differ only in case or spacing are one value.
    #[must_use]
    pub fn of(object: &StatementObject) -> Self {
        let mut hasher = blake3::Hasher::new_derive_key("brain:set-member-value");
        match object {
            StatementObject::Value(StatementValue::Text(text)) => {
                hasher.update(b"text\0");
                for (index, word) in text.split_whitespace().enumerate() {
                    if index > 0 {
                        hasher.update(b" ");
                    }
                    hasher.update(word.to_lowercase().as_bytes());
                }
            }
            other => {
                hasher.update(b"object\0");
                hasher.update(&crate::tables::statement::encode_object(other));
            }
        }
        let mut digest = [0u8; 16];
        digest.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
        Self(digest)
    }

    #[must_use]
    pub const fn to_bytes(self) -> [u8; 16] {
        self.0
    }
}

/// One distinct member of a set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SetMember {
    /// A value entity.
    Entity(EntityId),
    /// A literal value.
    Value(ValueDigest),
    /// A relation sense, the member of a between set.
    Relation(PredicateId),
    /// One occurrence, a member of an occurrence set.
    Event(EventId),
    /// A repeating happening told under an occurrence set: evidence that its
    /// count is open-ended, not an occurrence.
    OpenEnded(EventId),
    /// An occurrence of the set that only its telling keeps apart from an
    /// earlier one; it is also an [`Self::Event`] member.
    PossiblyRestated(EventId),
}

impl SetMember {
    /// The member a claim's object is in a relation or class set.
    #[must_use]
    pub fn of_object(object: &StatementObject) -> Self {
        match object {
            StatementObject::Entity(entity) => Self::Entity(*entity),
            other => Self::Value(ValueDigest::of(other)),
        }
    }
}

/// A member under a key: one row of one set.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SetEntry {
    key: SetKey,
    member: SetMember,
}

/// A member of a kind its key's sets never hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a {key:?} set holds no member {member:?}")]
pub struct MemberKindMismatch {
    key: SetKey,
    member: SetMember,
}

impl SetEntry {
    /// `member` under `key`, refused when the key's sets never hold that kind
    /// of member.
    pub fn new(key: SetKey, member: SetMember) -> Result<Self, MemberKindMismatch> {
        if key.admits(member) {
            Ok(Self { key, member })
        } else {
            Err(MemberKindMismatch { key, member })
        }
    }

    #[must_use]
    pub const fn key(&self) -> SetKey {
        self.key
    }

    #[must_use]
    pub const fn member(&self) -> SetMember {
        self.member
    }

    fn tail(&self) -> SetTail {
        let mut tail = [0u8; 21];
        match (self.key, self.member) {
            (SetKey::Between(object), SetMember::Relation(predicate)) => {
                tail[..16].copy_from_slice(&object.to_bytes());
                tail[16..20].copy_from_slice(&predicate.raw().to_be_bytes());
            }
            (key, member) => {
                let (prefix, _) = key.prefix();
                tail[..4].copy_from_slice(&prefix[..4]);
                let (tag, bytes) = match member {
                    SetMember::Entity(entity) => (MEMBER_ENTITY, entity.to_bytes()),
                    SetMember::Value(value) => (MEMBER_VALUE, value.to_bytes()),
                    SetMember::Event(event) => (MEMBER_EVENT, event.to_bytes()),
                    SetMember::OpenEnded(event) => (MEMBER_OPEN_ENDED, event.to_bytes()),
                    SetMember::PossiblyRestated(event) => {
                        (MEMBER_POSSIBLY_RESTATED, event.to_bytes())
                    }
                    SetMember::Relation(_) => unreachable!("SetEntry::new admits no such member"),
                };
                tail[4] = tag;
                tail[5..].copy_from_slice(&bytes);
            }
        }
        tail
    }

    /// The member a stored tail names under `key`; `None` for bytes no entry
    /// under `key` writes.
    fn member_of(key: SetKey, tail: &SetTail) -> Option<SetMember> {
        let (prefix, len) = key.prefix();
        if tail[..len] != prefix[..len] {
            return None;
        }
        match key {
            SetKey::Between(_) => {
                let raw = u32::from_be_bytes(tail[16..20].try_into().ok()?);
                (tail[20] == 0).then_some(SetMember::Relation(PredicateId::from(raw)))
            }
            SetKey::Relation(_) | SetKey::Class(_) => {
                let bytes: [u8; 16] = tail[5..].try_into().ok()?;
                match tail[4] {
                    MEMBER_ENTITY => Some(SetMember::Entity(EntityId::from_bytes(bytes))),
                    MEMBER_VALUE => Some(SetMember::Value(ValueDigest(bytes))),
                    _ => None,
                }
            }
            SetKey::Occurrences(_) | SetKey::OccurrencesOfClass(_) => {
                let event = EventId::from_bytes(tail[5..].try_into().ok()?);
                match tail[4] {
                    MEMBER_EVENT => Some(SetMember::Event(event)),
                    MEMBER_OPEN_ENDED => Some(SetMember::OpenEnded(event)),
                    MEMBER_POSSIBLY_RESTATED => Some(SetMember::PossiblyRestated(event)),
                    _ => None,
                }
            }
        }
    }

    fn member_key(&self, scope: RowScope, holder: EntityId) -> SetMemberKey {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            holder.to_bytes(),
            self.key.kind(),
            self.tail(),
        )
    }

    fn claim_key(&self, scope: RowScope, holder: EntityId, claim: StatementId) -> SetClaimKey {
        let (ns, space, holder, kind, tail) = self.member_key(scope, holder);
        (ns, space, holder, kind, tail, claim.to_bytes())
    }
}

/// A stored set row whose bytes no entry under its key writes.
#[derive(Debug, thiserror::Error)]
#[error("set row under {key:?} holds bytes no member encodes")]
pub struct CorruptSetRow {
    key: SetKey,
}

/// Why a set read failed.
#[derive(Debug, thiserror::Error)]
pub enum SetReadError {
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Corrupt(#[from] CorruptSetRow),
}

/// The inclusive range of [`SET_MEMBERS_TABLE`] rows holding `holder`'s set
/// under `key` in `scope`.
#[must_use]
pub fn set_bounds(scope: RowScope, holder: EntityId, key: SetKey) -> (SetMemberKey, SetMemberKey) {
    let (prefix, len) = key.prefix();
    let mut low = [0u8; 21];
    let mut high = [0xffu8; 21];
    low[..len].copy_from_slice(&prefix[..len]);
    high[..len].copy_from_slice(&prefix[..len]);
    let at = |tail| {
        (
            scope.namespace_id,
            scope.space_id_bytes,
            holder.to_bytes(),
            key.kind(),
            tail,
        )
    };
    (at(low), at(high))
}

/// The inclusive range of [`SET_MEMBER_CLAIMS_TABLE`] rows supporting
/// `entry` of `holder` in `scope`.
#[must_use]
pub fn member_claim_bounds(
    scope: RowScope,
    holder: EntityId,
    entry: SetEntry,
) -> (SetClaimKey, SetClaimKey) {
    let (ns, space, holder, kind, tail) = entry.member_key(scope, holder);
    (
        (ns, space, holder, kind, tail, [0u8; 16]),
        (ns, space, holder, kind, tail, [0xffu8; 16]),
    )
}

/// The inclusive ranges of both tables' rows in `scope`, every holder.
#[must_use]
pub fn scope_bounds(scope: RowScope) -> ((SetMemberKey, SetMemberKey), (SetClaimKey, SetClaimKey)) {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (
        (
            (ns, space, [0u8; 16], 0, [0u8; 21]),
            (ns, space, [0xffu8; 16], u8::MAX, [0xffu8; 21]),
        ),
        (
            (ns, space, [0u8; 16], 0, [0u8; 21], [0u8; 16]),
            (ns, space, [0xffu8; 16], u8::MAX, [0xffu8; 21], [0xffu8; 16]),
        ),
    )
}

/// File `claim` as support of `entry` in `holder`'s sets.
///
/// Returns `true` when the claim made `entry` a member; a claim already filed
/// changes nothing.
pub fn file_claim(
    members: &mut Table<'_, SetMemberKey, u32>,
    claims: &mut Table<'_, SetClaimKey, ()>,
    scope: RowScope,
    holder: EntityId,
    entry: SetEntry,
    claim: StatementId,
) -> Result<bool, redb::StorageError> {
    if claims
        .insert(&entry.claim_key(scope, holder, claim), &())?
        .is_some()
    {
        return Ok(false);
    }
    let key = entry.member_key(scope, holder);
    let support = members.get(&key)?.map_or(0, |count| count.value());
    members.insert(&key, &support.saturating_add(1))?;
    Ok(support == 0)
}

/// Withdraw `claim`'s support of `entry` in `holder`'s sets.
///
/// Returns `true` when `entry` lost its last supporting claim and left the
/// set; a claim not filed changes nothing.
pub fn unfile_claim(
    members: &mut Table<'_, SetMemberKey, u32>,
    claims: &mut Table<'_, SetClaimKey, ()>,
    scope: RowScope,
    holder: EntityId,
    entry: SetEntry,
    claim: StatementId,
) -> Result<bool, redb::StorageError> {
    if claims
        .remove(&entry.claim_key(scope, holder, claim))?
        .is_none()
    {
        return Ok(false);
    }
    let key = entry.member_key(scope, holder);
    let support = members.get(&key)?.map_or(0, |count| count.value());
    if support <= 1 {
        members.remove(&key)?;
        Ok(true)
    } else {
        members.insert(&key, &(support - 1))?;
        Ok(false)
    }
}

/// One member of a set and the number of the holder's claims supporting it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SetRow {
    pub member: SetMember,
    pub claims: u32,
}

/// One set's members in member order, read one row at a time, so several
/// sets of one holder can be walked in step: a union or a merge-join.
pub struct SetCursor<'t> {
    key: SetKey,
    rows: redb::Range<'t, SetMemberKey, u32>,
    head: Option<SetRow>,
    read: bool,
}

impl<'t> SetCursor<'t> {
    /// The start of `holder`'s set under `key` in `scope`.
    pub fn open(
        members: &'t impl ReadableTable<SetMemberKey, u32>,
        scope: RowScope,
        holder: EntityId,
        key: SetKey,
    ) -> Result<Self, redb::StorageError> {
        let (low, high) = set_bounds(scope, holder, key);
        Ok(Self {
            key,
            rows: members.range(low..=high)?,
            head: None,
            read: false,
        })
    }

    #[must_use]
    pub const fn key(&self) -> SetKey {
        self.key
    }

    /// Whether the current member was already read, so a [`Self::peek`]
    /// reads no row.
    #[must_use]
    pub const fn is_read(&self) -> bool {
        self.read
    }

    /// The current member, `None` past the set's end. Reads at most one row.
    pub fn peek(&mut self) -> Result<Option<SetRow>, SetReadError> {
        if !self.read {
            self.head = match self.rows.next() {
                Some(row) => {
                    let (stored, claims) = row?;
                    let (.., tail) = stored.value();
                    let member = SetEntry::member_of(self.key, &tail)
                        .ok_or(CorruptSetRow { key: self.key })?;
                    Some(SetRow {
                        member,
                        claims: claims.value(),
                    })
                }
                None => None,
            };
            self.read = true;
        }
        Ok(self.head)
    }

    /// Move past the current member.
    pub fn advance(&mut self) {
        if self.head.is_some() {
            self.read = false;
        }
    }
}

/// The members every cursor's set holds, in member order, at most `limit` of
/// them: a merge-join that reads each set's rows once, O(k₁ + … + kₙ).
pub fn intersect_sets(
    cursors: &mut [SetCursor<'_>],
    limit: usize,
) -> Result<Vec<SetMember>, SetReadError> {
    let mut shared = Vec::new();
    if cursors.is_empty() {
        return Ok(shared);
    }
    'members: while shared.len() < limit {
        let mut greatest: Option<SetMember> = None;
        for cursor in cursors.iter_mut() {
            match cursor.peek()? {
                Some(row) => {
                    if greatest.is_none_or(|greatest| row.member > greatest) {
                        greatest = Some(row.member);
                    }
                }
                None => break 'members,
            }
        }
        let Some(greatest) = greatest else {
            break;
        };
        let mut all = true;
        for cursor in cursors.iter_mut() {
            while let Some(row) = cursor.peek()? {
                if row.member >= greatest {
                    break;
                }
                cursor.advance();
            }
            if cursor.peek()?.map(|row| row.member) != Some(greatest) {
                all = false;
            }
        }
        if all {
            shared.push(greatest);
            for cursor in cursors.iter_mut() {
                cursor.advance();
            }
        }
    }
    Ok(shared)
}

/// `holder`'s members under `key` in `scope` after `after` (exclusive, `None`
/// from the start), ascending by member, at most `limit` of them. Reads one
/// range: the rows read are the members returned plus one.
pub fn set_rows(
    members: &impl ReadableTable<SetMemberKey, u32>,
    scope: RowScope,
    holder: EntityId,
    key: SetKey,
    after: Option<SetMember>,
    limit: usize,
) -> Result<Vec<SetRow>, SetReadError> {
    let (low, high) = set_bounds(scope, holder, key);
    let start = match after {
        Some(member) => match SetEntry::new(key, member) {
            Ok(entry) => entry.member_key(scope, holder),
            Err(_) => return Ok(Vec::new()),
        },
        None => low,
    };
    let mut rows = Vec::new();
    for row in members.range(start..=high)? {
        let (stored, claims) = row?;
        let (.., tail) = stored.value();
        let member = SetEntry::member_of(key, &tail).ok_or(CorruptSetRow { key })?;
        if after == Some(member) {
            continue;
        }
        if rows.len() == limit {
            break;
        }
        rows.push(SetRow {
            member,
            claims: claims.value(),
        });
    }
    Ok(rows)
}

/// The number of `holder`'s members under `key` in `scope`: exact, and read
/// from the set's own range.
pub fn set_len(
    members: &impl ReadableTable<SetMemberKey, u32>,
    scope: RowScope,
    holder: EntityId,
    key: SetKey,
) -> Result<u32, redb::StorageError> {
    let (low, high) = set_bounds(scope, holder, key);
    let mut count = 0u32;
    for row in members.range(low..=high)? {
        row?;
        count = count.saturating_add(1);
    }
    Ok(count)
}

/// What one occurrence set of a holder counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OccurrenceCounts {
    /// Distinct occurrences, however often each was told.
    pub occurrences: u32,
    /// Repeating happenings told under the set, counted apart: the number
    /// of occurrences is open-ended when any is listed.
    pub open_ended: u32,
    /// Occurrences only their telling keeps apart from an earlier one.
    pub possibly_restated: u32,
}

impl OccurrenceCounts {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.occurrences == 0 && self.open_ended == 0
    }

    /// Both counts together, member by member.
    #[must_use]
    pub const fn plus(self, other: Self) -> Self {
        Self {
            occurrences: self.occurrences.saturating_add(other.occurrences),
            open_ended: self.open_ended.saturating_add(other.open_ended),
            possibly_restated: self
                .possibly_restated
                .saturating_add(other.possibly_restated),
        }
    }
}

/// What `holder`'s occurrence set under `key` counts: one range, exact. A
/// key that is not an occurrence key counts nothing.
pub fn occurrence_counts(
    members: &impl ReadableTable<SetMemberKey, u32>,
    scope: RowScope,
    holder: EntityId,
    key: SetKey,
) -> Result<OccurrenceCounts, SetReadError> {
    let mut counts = OccurrenceCounts::default();
    if !matches!(key, SetKey::Occurrences(_) | SetKey::OccurrencesOfClass(_)) {
        return Ok(counts);
    }
    let (low, high) = set_bounds(scope, holder, key);
    for row in members.range(low..=high)? {
        let (stored, _) = row?;
        let (.., tail) = stored.value();
        let tally = match SetEntry::member_of(key, &tail).ok_or(CorruptSetRow { key })? {
            SetMember::Event(_) => &mut counts.occurrences,
            SetMember::OpenEnded(_) => &mut counts.open_ended,
            SetMember::PossiblyRestated(_) => &mut counts.possibly_restated,
            SetMember::Entity(_) | SetMember::Value(_) | SetMember::Relation(_) => {
                return Err(CorruptSetRow { key }.into())
            }
        };
        *tally = tally.saturating_add(1);
    }
    Ok(counts)
}

/// The claims supporting `entry` in `holder`'s sets, ascending by statement
/// id, at most `limit` of them.
pub fn member_claims(
    claims: &impl ReadableTable<SetClaimKey, ()>,
    scope: RowScope,
    holder: EntityId,
    entry: SetEntry,
    limit: usize,
) -> Result<Vec<StatementId>, redb::StorageError> {
    let (low, high) = member_claim_bounds(scope, holder, entry);
    let mut ids = Vec::new();
    for row in claims.range(low..=high)?.take(limit) {
        ids.push(StatementId::from_bytes(row?.0.value().5));
    }
    Ok(ids)
}

/// Erase every set row of `scope`, both tables, and return the member rows
/// erased.
pub fn purge_scope(
    members: &mut Table<'_, SetMemberKey, u32>,
    claims: &mut Table<'_, SetClaimKey, ()>,
    scope: RowScope,
) -> Result<u64, redb::StorageError> {
    let ((m_low, m_high), (c_low, c_high)) = scope_bounds(scope);
    let mut erased = 0u64;
    for row in members.extract_if(m_low..=m_high, |_, _| true)? {
        row?;
        erased += 1;
    }
    for row in claims.extract_if(c_low..=c_high, |_, _| true)? {
        row?;
    }
    Ok(erased)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::{ReadableDatabase, ReadableTableMetadata, Value};

    const NS: u32 = 7;
    const SPACE: [u8; 16] = [0xA1; 16];

    fn scope() -> RowScope {
        RowScope::from_bytes(NS, SPACE)
    }

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn claim(byte: u8) -> StatementId {
        StatementId::from_bytes([byte; 16])
    }

    fn text(value: &str) -> SetMember {
        SetMember::of_object(&StatementObject::Value(StatementValue::Text(value.into())))
    }

    fn relation(id: u32) -> SetKey {
        SetKey::Relation(PredicateId::from(id))
    }

    fn file(
        db: &redb::Database,
        scope: RowScope,
        holder: EntityId,
        entry: SetEntry,
        by: StatementId,
        filed: bool,
    ) -> bool {
        let wtxn = db.begin_write().unwrap();
        let changed = {
            let mut members = wtxn.open_table(SET_MEMBERS_TABLE).unwrap();
            let mut claims = wtxn.open_table(SET_MEMBER_CLAIMS_TABLE).unwrap();
            if filed {
                file_claim(&mut members, &mut claims, scope, holder, entry, by).unwrap()
            } else {
                unfile_claim(&mut members, &mut claims, scope, holder, entry, by).unwrap()
            }
        };
        wtxn.commit().unwrap();
        changed
    }

    fn members(db: &redb::Database, holder: EntityId, key: SetKey) -> Vec<SetRow> {
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
        set_rows(&table, scope(), holder, key, None, usize::MAX).unwrap()
    }

    /// A member row is 58 key bytes and 4 value bytes; a supporting claim
    /// row is 74 key bytes and none.
    #[test]
    fn set_rows_have_fixed_widths() {
        assert_eq!(<SetMemberKey as Value>::fixed_width(), Some(58));
        assert_eq!(<u32 as Value>::fixed_width(), Some(4));
        assert_eq!(<SetClaimKey as Value>::fixed_width(), Some(74));
    }

    /// Texts differing only in case and spacing are one value; another text
    /// and a number are not.
    #[test]
    fn a_value_is_its_text_with_case_and_spacing_folded() {
        assert_eq!(text("Metformin  500 mg"), text("metformin 500 MG"));
        assert_ne!(text("metformin"), text("lisinopril"));
        assert_ne!(
            text("5"),
            SetMember::of_object(&StatementObject::Value(StatementValue::Integer(5)))
        );
    }

    /// A relation or class set holds values; a between set holds relation
    /// senses, and nothing else is accepted.
    #[test]
    fn an_entry_admits_only_its_keys_member_kind() {
        let sense = SetMember::Relation(PredicateId::from(3));
        assert!(SetEntry::new(relation(1), text("x")).is_ok());
        assert!(SetEntry::new(
            SetKey::Class(EntityTypeId::from(2)),
            SetMember::Entity(entity(1))
        )
        .is_ok());
        assert!(SetEntry::new(SetKey::Between(entity(1)), sense).is_ok());
        assert!(SetEntry::new(relation(1), sense).is_err());
        assert!(SetEntry::new(SetKey::Between(entity(1)), text("x")).is_err());
    }

    /// Two claims of one value are one member supported twice; the member
    /// leaves with its last claim, and re-filing or re-unfiling a claim
    /// changes nothing.
    #[test]
    fn a_member_lives_exactly_as_long_as_its_claims() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let entry = SetEntry::new(relation(1), text("metformin")).unwrap();
        assert!(file(&db, scope(), entity(1), entry, claim(1), true));
        assert!(!file(&db, scope(), entity(1), entry, claim(1), true));
        assert!(!file(&db, scope(), entity(1), entry, claim(2), true));
        assert_eq!(
            members(&db, entity(1), relation(1)),
            vec![SetRow {
                member: text("metformin"),
                claims: 2
            }]
        );
        assert!(!file(&db, scope(), entity(1), entry, claim(1), false));
        assert!(!file(&db, scope(), entity(1), entry, claim(1), false));
        assert_eq!(members(&db, entity(1), relation(1))[0].claims, 1);
        assert!(file(&db, scope(), entity(1), entry, claim(2), false));
        assert!(members(&db, entity(1), relation(1)).is_empty());
        let rtxn = db.begin_read().unwrap();
        assert!(rtxn
            .open_table(SET_MEMBERS_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
        assert!(rtxn
            .open_table(SET_MEMBER_CLAIMS_TABLE)
            .unwrap()
            .is_empty()
            .unwrap());
    }

    /// One set is one range: another holder, another key, another key kind,
    /// another space and another namespace all sort outside it.
    #[test]
    fn a_set_range_holds_only_its_holder_and_key() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let here = SetEntry::new(relation(1), text("a")).unwrap();
        file(&db, scope(), entity(1), here, claim(1), true);
        file(
            &db,
            scope(),
            entity(1),
            SetEntry::new(relation(1), SetMember::Entity(entity(9))).unwrap(),
            claim(2),
            true,
        );
        file(&db, scope(), entity(2), here, claim(3), true);
        file(
            &db,
            scope(),
            entity(1),
            SetEntry::new(relation(2), text("b")).unwrap(),
            claim(4),
            true,
        );
        file(
            &db,
            scope(),
            entity(1),
            SetEntry::new(SetKey::Class(EntityTypeId::from(1)), text("c")).unwrap(),
            claim(5),
            true,
        );
        file(
            &db,
            RowScope::from_bytes(NS, [0xA2; 16]),
            entity(1),
            here,
            claim(6),
            true,
        );
        file(
            &db,
            RowScope::from_bytes(NS + 1, SPACE),
            entity(1),
            here,
            claim(7),
            true,
        );
        let set = members(&db, entity(1), relation(1));
        assert_eq!(
            set.iter().map(|row| row.member).collect::<Vec<_>>(),
            vec![SetMember::Entity(entity(9)), text("a")]
        );
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
        assert_eq!(set_len(&table, scope(), entity(1), relation(1)).unwrap(), 2);
    }

    /// A between set lists the relation senses of one holder with one value
    /// entity, ascending, and pages resume after the last member returned.
    #[test]
    fn a_between_set_lists_relations_to_one_object_in_pages() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let key = SetKey::Between(entity(5));
        for sense in [3u32, 1, 2] {
            let entry = SetEntry::new(key, SetMember::Relation(PredicateId::from(sense))).unwrap();
            file(&db, scope(), entity(1), entry, claim(sense as u8), true);
        }
        let other = SetEntry::new(
            SetKey::Between(entity(6)),
            SetMember::Relation(PredicateId::from(9)),
        )
        .unwrap();
        file(&db, scope(), entity(1), other, claim(9), true);
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
        let first = set_rows(&table, scope(), entity(1), key, None, 2).unwrap();
        let sense = |id| SetMember::Relation(PredicateId::from(id));
        assert_eq!(
            first.iter().map(|row| row.member).collect::<Vec<_>>(),
            vec![sense(1), sense(2)]
        );
        let rest = set_rows(&table, scope(), entity(1), key, Some(sense(2)), 2).unwrap();
        assert_eq!(
            rest.iter().map(|row| row.member).collect::<Vec<_>>(),
            vec![sense(3)]
        );
    }

    /// Two sets of one holder intersect by a merge-join on the member: only
    /// members both hold, in member order, each set's rows read once.
    #[test]
    fn two_sets_of_a_holder_intersect_on_their_shared_members() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let class = SetKey::Class(EntityTypeId::from(4));
        for byte in [2u8, 3, 5, 8] {
            let entry = SetEntry::new(relation(1), SetMember::Entity(entity(byte))).unwrap();
            file(&db, scope(), entity(1), entry, claim(byte), true);
        }
        for byte in [3u8, 4, 8, 9] {
            let entry = SetEntry::new(class, SetMember::Entity(entity(byte))).unwrap();
            file(&db, scope(), entity(1), entry, claim(100 + byte), true);
        }
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
        let mut cursors = vec![
            SetCursor::open(&table, scope(), entity(1), relation(1)).unwrap(),
            SetCursor::open(&table, scope(), entity(1), class).unwrap(),
        ];
        assert_eq!(
            intersect_sets(&mut cursors, usize::MAX).unwrap(),
            vec![SetMember::Entity(entity(3)), SetMember::Entity(entity(8))]
        );
        let mut empty = vec![
            SetCursor::open(&table, scope(), entity(1), relation(1)).unwrap(),
            SetCursor::open(&table, scope(), entity(1), relation(2)).unwrap(),
        ];
        assert!(intersect_sets(&mut empty, usize::MAX).unwrap().is_empty());
    }

    /// A member's claims are one range, and purging a space erases its rows
    /// from both tables and nothing of another space.
    #[test]
    fn purging_a_space_erases_its_sets_only() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let entry = SetEntry::new(relation(1), text("a")).unwrap();
        file(&db, scope(), entity(1), entry, claim(1), true);
        file(&db, scope(), entity(1), entry, claim(2), true);
        let other = RowScope::from_bytes(NS, [0xA2; 16]);
        file(&db, other, entity(1), entry, claim(3), true);
        {
            let rtxn = db.begin_read().unwrap();
            let claims = rtxn.open_table(SET_MEMBER_CLAIMS_TABLE).unwrap();
            assert_eq!(
                member_claims(&claims, scope(), entity(1), entry, 8).unwrap(),
                vec![claim(1), claim(2)]
            );
        }
        let wtxn = db.begin_write().unwrap();
        {
            let mut members = wtxn.open_table(SET_MEMBERS_TABLE).unwrap();
            let mut claims = wtxn.open_table(SET_MEMBER_CLAIMS_TABLE).unwrap();
            assert_eq!(purge_scope(&mut members, &mut claims, scope()).unwrap(), 1);
            assert_eq!(members.len().unwrap(), 1);
            assert_eq!(claims.len().unwrap(), 1);
        }
        wtxn.commit().unwrap();
    }
}
