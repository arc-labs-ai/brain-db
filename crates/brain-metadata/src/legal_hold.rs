//! §8's legal hold: the record that blocks consolidation, abstraction and
//! eviction, and refuses an erasure (§9a).
//!
//! A hold is set on a scope, never on a row. The scope is a space, or a
//! `(space, subject)` pair. A row-level hold would have to be consulted by
//! every one of the four mechanisms on every row; a scope-level hold is one
//! check at the top of each pass.
//!
//! A hold requires `ADMIN` and is recorded with who set it and when. A hold
//! is refused on a space whose placement is retiring: the delete already
//! claimed it, and the hold check and the claim share redb's single writer.
//!
//! **What a hold refuses, it refuses whole.** An erasure request for a subject
//! under hold is refused with the hold named — never queued, never partially
//! applied. A right-to-be-forgotten request and a litigation hold are legally
//! irreconcilable, the engine cannot adjudicate law, and only a refusal is
//! recoverable: an erasure that honoured the request has already destroyed
//! what the hold existed to preserve.
//!
//! **The gate is the destruction record, and that is the last moment a hold
//! can act.** Phase 1's first durable act is appending the destruction record
//! and confirming its write-once replica; after that the subject's payload is
//! unrecoverable in every copy a key reaches, and no hold can un-destroy a key.
//! So a hold placed after that instant is **too late**, and the live-store half
//! of phase 1 deliberately does not consult one: refusing the resume would
//! leave the membership residue and the un-orphaned entity rows in place with
//! nothing left for the hold to preserve, which is worse than either obligation
//! alone.
//!
//! **Who the setter is, and the limit on that.** The `set_by` string is
//! supplied by the operator who places the hold. The engine records it and
//! cannot verify it: the admin surface authorises on a shared operator secret,
//! which names nobody. The field is attribution, not authentication, and a
//! reader of a hold must not read it as proof of identity.
//!
//! This record is an identifier the erasure cannot reach. A hold names
//! `(namespace, space, subject)` in the clear, holds no content, and by
//! construction outlives the erasure it refused. It has no retention bound.
//!
//! Consolidation, abstraction and eviction must each call
//! [`legal_holds_covering`] at the top of their pass and skip a held scope.
//! EVICTION NOW DOES. Consolidation and abstraction still do not, so the hold
//! blocks the erasure and the eviction and nothing else —
//! a stated gap, not an assumed capability.

use std::fmt::Write as _;

use brain_core::SpaceId;
use brain_storage::NamespaceUuid;
use redb::{ReadableTable, TableDefinition};
use uuid::Uuid;

use crate::space_placement::PlacementError;
use crate::space_retirement::placement_retiring;
use crate::tables::entity_mention::SubjectId;
use crate::tables::scope::RowScope;

/// Holds keyed `(namespace_id, space_id_bytes, scope_tail)` → [`LegalHoldRow`].
///
/// The 17-byte tail is a discriminant byte followed by a subject id. `0`
/// names the whole space and carries sixteen zero bytes; `1` names one
/// subject and carries its id. A discriminant rather than a sentinel subject
/// id means no hold borrows the subject id space and no subject value can be
/// mistaken for a space-wide hold. `0` sorts before `1`, so one range over a
/// space reads its space-wide hold first and then its per-subject holds.
pub const LEGAL_HOLDS_TABLE: TableDefinition<'static, (u32, [u8; 16], [u8; 17]), LegalHoldRow> =
    TableDefinition::new("legal_holds");

/// What a hold covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HoldScope {
    /// Every subject in the space, and the space itself.
    Space,
    /// One subject in the space.
    Subject(SubjectId),
}

impl HoldScope {
    /// Encode this scope as the table-key tail.
    #[must_use]
    pub const fn tail(self) -> [u8; 17] {
        let mut out = [0u8; 17];
        match self {
            Self::Space => out,
            Self::Subject(subject) => {
                out[0] = 1;
                let bytes = subject.to_bytes();
                let mut i = 0;
                while i < 16 {
                    out[i + 1] = bytes[i];
                    i += 1;
                }
                out
            }
        }
    }

    /// Decode a table-key tail, refusing names this build cannot report.
    #[must_use]
    pub fn from_tail(tail: [u8; 17]) -> Option<Self> {
        match tail[0] {
            0 if tail[1..] == [0u8; 16] => Some(Self::Space),
            1 => {
                let mut subject = [0u8; 16];
                subject.copy_from_slice(&tail[1..]);
                Some(Self::Subject(SubjectId::from_bytes(subject)))
            }
            _ => None,
        }
    }
}

/// A hold as it is stored: who placed it, when, and the obligation it names.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct LegalHoldRow {
    /// Operator-supplied attribution, not proof of identity.
    pub set_by: String,
    pub set_at_unix_ms: u64,
    /// The obligation in the operator's own words, never subject content.
    /// This record is retained past every erasure it refuses, so content here
    /// is content no erasure reaches.
    pub reason: String,
}
crate::impl_redb_rkyv_value!(LegalHoldRow, "brain_metadata::LegalHoldRow");

/// A hold, with the scope it covers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegalHold {
    pub namespace_id: u32,
    pub space_id_bytes: [u8; 16],
    pub covers: HoldScope,
    pub set_by: String,
    pub set_at_unix_ms: u64,
    pub reason: String,
}

fn hex16(b: &[u8; 16]) -> String {
    let mut out = String::with_capacity(32);
    for byte in b {
        write!(&mut out, "{byte:02x}").expect("writing to a String cannot fail");
    }
    out
}

impl std::fmt::Display for LegalHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let covers = match self.covers {
            HoldScope::Space => "the whole space".to_owned(),
            HoldScope::Subject(subject) => format!("subject {}", hex16(&subject.to_bytes())),
        };
        write!(
            f,
            "legal hold on space {} ({covers}) set by {} at {}ms: {}",
            hex16(&self.space_id_bytes),
            self.set_by,
            self.set_at_unix_ms,
            self.reason
        )
    }
}

/// Why a hold could not be read or written.
#[derive(thiserror::Error, Debug)]
pub enum LegalHoldError {
    /// A stored hold names a scope this build cannot read. Reported rather
    /// than skipped: a hold that cannot be named cannot be named in the
    /// refusal it is supposed to produce, and treating it as absent would let
    /// an erasure through the gate it exists to close.
    #[error("a stored legal hold names an unreadable scope")]
    Unreadable,

    /// The space is being deleted, so no hold can be placed on it.
    #[error("space is being deleted")]
    SpaceRetiring,

    /// The space's placement could not be read.
    #[error("legal hold placement: {0}")]
    Placement(#[from] PlacementError),

    /// redb failed.
    #[error("legal hold storage: {0}")]
    Storage(String),
}

fn storage<E: std::fmt::Display>(what: &str, e: &E) -> LegalHoldError {
    LegalHoldError::Storage(format!("{what}: {e}"))
}

fn key(scope: RowScope, covers: HoldScope) -> (u32, [u8; 16], [u8; 17]) {
    (scope.namespace_id, scope.space_id_bytes, covers.tail())
}

fn materialize(scope: RowScope, covers: HoldScope, row: LegalHoldRow) -> LegalHold {
    LegalHold {
        namespace_id: scope.namespace_id,
        space_id_bytes: scope.space_id_bytes,
        covers,
        set_by: row.set_by,
        set_at_unix_ms: row.set_at_unix_ms,
        reason: row.reason,
    }
}

fn covering<T>(
    table: &T,
    scope: RowScope,
    subject: SubjectId,
) -> Result<Vec<LegalHold>, LegalHoldError>
where
    T: ReadableTable<(u32, [u8; 16], [u8; 17]), LegalHoldRow>,
{
    let mut holds = Vec::with_capacity(2);
    for covers in [HoldScope::Space, HoldScope::Subject(subject)] {
        let k = key(scope, covers);
        let Some(value) = table.get(&k).map_err(|e| storage("reading hold", &e))? else {
            continue;
        };
        holds.push(materialize(scope, covers, value.value()));
    }
    Ok(holds)
}

fn in_space<T>(table: &T, scope: RowScope) -> Result<Vec<LegalHold>, LegalHoldError>
where
    T: ReadableTable<(u32, [u8; 16], [u8; 17]), LegalHoldRow>,
{
    let start = (scope.namespace_id, scope.space_id_bytes, [0u8; 17]);
    let end = (scope.namespace_id, scope.space_id_bytes, [0xFFu8; 17]);
    let mut holds = Vec::new();
    for entry in table
        .range(start..=end)
        .map_err(|e| storage("reading hold range", &e))?
    {
        let (key, value) = entry.map_err(|e| storage("reading hold range entry", &e))?;
        let covers = HoldScope::from_tail(key.value().2).ok_or(LegalHoldError::Unreadable)?;
        holds.push(materialize(scope, covers, value.value()));
    }
    Ok(holds)
}

/// Place a legal hold on a scope, preserving the first attribution forever.
///
/// `namespace` is the placement address of `scope`'s namespace. A space whose
/// placement is retiring is refused with nothing written. An existing hold is
/// left exactly as it stands and returns `Ok(false)`. The caller commits the
/// supplied transaction.
///
/// # Errors
/// Returns [`LegalHoldError::SpaceRetiring`] for a space being deleted,
/// [`LegalHoldError::Placement`] when its placement cannot be read, or
/// [`LegalHoldError::Storage`] when redb cannot open, read, or write the hold
/// table.
pub fn legal_hold_set(
    wtxn: &redb::WriteTransaction,
    namespace: NamespaceUuid,
    scope: RowScope,
    covers: HoldScope,
    set_by: &str,
    reason: &str,
    at_unix_ms: u64,
) -> Result<bool, LegalHoldError> {
    let space = SpaceId(Uuid::from_bytes(scope.space_id_bytes));
    if placement_retiring(wtxn, namespace, space)? {
        return Err(LegalHoldError::SpaceRetiring);
    }
    let mut table = wtxn
        .open_table(LEGAL_HOLDS_TABLE)
        .map_err(|e| storage("opening hold table", &e))?;
    let k = key(scope, covers);
    if table
        .get(&k)
        .map_err(|e| storage("reading hold", &e))?
        .is_some()
    {
        return Ok(false);
    }
    let row = LegalHoldRow {
        set_by: set_by.to_owned(),
        set_at_unix_ms: at_unix_ms,
        reason: reason.to_owned(),
    };
    table
        .insert(&k, &row)
        .map_err(|e| storage("writing hold", &e))?;
    Ok(true)
}

/// Release a legal hold, returning whether one was present.
///
/// Releasing an absent hold is `Ok(false)`. The caller commits the supplied
/// transaction.
///
/// # Errors
/// Returns [`LegalHoldError::Storage`] when redb cannot open, read, or delete
/// from the hold table.
pub fn legal_hold_release(
    wtxn: &redb::WriteTransaction,
    scope: RowScope,
    covers: HoldScope,
) -> Result<bool, LegalHoldError> {
    let mut table = wtxn
        .open_table(LEGAL_HOLDS_TABLE)
        .map_err(|e| storage("opening hold table", &e))?;
    let k = key(scope, covers);
    let present = table
        .get(&k)
        .map_err(|e| storage("reading hold", &e))?
        .is_some();
    if present {
        table
            .remove(&k)
            .map_err(|e| storage("releasing hold", &e))?;
    }
    Ok(present)
}

/// List every hold in a space, with the space-wide hold first.
///
/// # Errors
/// Returns [`LegalHoldError::Unreadable`] for an unrecognised key tail, or
/// [`LegalHoldError::Storage`] when redb cannot read the table or range.
pub fn legal_holds_in_space(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
) -> Result<Vec<LegalHold>, LegalHoldError> {
    let table = match rtxn.open_table(LEGAL_HOLDS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(e) => return Err(storage("opening hold table", &e)),
    };
    in_space(&table, scope)
}

/// List every hold in a space inside the caller's write transaction, with the
/// space-wide hold first. A space with any hold, space-wide or for one
/// subject, cannot be deleted.
///
/// # Errors
/// Returns [`LegalHoldError::Unreadable`] for an unrecognised key tail, or
/// [`LegalHoldError::Storage`] when redb cannot read the table or range.
pub fn legal_holds_in_space_in_write(
    wtxn: &redb::WriteTransaction,
    scope: RowScope,
) -> Result<Vec<LegalHold>, LegalHoldError> {
    let table = match wtxn.open_table(LEGAL_HOLDS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(e) => return Err(storage("opening hold table", &e)),
    };
    in_space(&table, scope)
}

/// Consult the space-wide and subject-specific holds before an erasure.
///
/// An erasure is namespace-wide (§9a), so a caller driving one must run this
/// consult over **every** space the namespace registry names for the subject
/// and refuse if any answers non-empty, **before** the first destruction record
/// is appended. The key half of phase 1 is namespace-scoped — one call
/// destroys the subject's key for the whole namespace — so consulting one
/// space at a time as the run proceeds would destroy the key before reaching
/// the space that held it.
///
/// Consolidation, abstraction and eviction must each call this at the top of
/// their pass and skip a held scope. EVICTION NOW DOES, inside its own write
/// transaction so a hold placed after a plan still refuses; the other two do
/// not yet. This function
/// does not imply that gap is closed.
///
/// # Errors
/// Returns [`LegalHoldError::Storage`] when redb cannot open or read the hold
/// table, or [`LegalHoldError::Unreadable`] if a stored scope cannot be named.
pub fn legal_holds_covering(
    rtxn: &redb::ReadTransaction,
    scope: RowScope,
    subject: SubjectId,
) -> Result<Vec<LegalHold>, LegalHoldError> {
    let table = match rtxn.open_table(LEGAL_HOLDS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(e) => return Err(storage("opening hold table", &e)),
    };
    covering(&table, scope, subject)
}

/// Consult the space-wide and subject-specific holds inside the erasure gate's
/// write transaction.
///
/// # Errors
/// Returns [`LegalHoldError::Storage`] when redb cannot open or read the hold
/// table, or [`LegalHoldError::Unreadable`] if a stored scope cannot be named.
pub fn legal_holds_covering_in_write(
    wtxn: &redb::WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
) -> Result<Vec<LegalHold>, LegalHoldError> {
    let table = match wtxn.open_table(LEGAL_HOLDS_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(Vec::new()),
        Err(e) => return Err(storage("opening hold table", &e)),
    };
    covering(&table, scope, subject)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use brain_core::NamespaceId;
    use redb::ReadableDatabase;

    fn namespace() -> NamespaceUuid {
        NamespaceUuid::from_bytes([0xCD; 16])
    }

    fn scope() -> RowScope {
        RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn subject_one() -> SubjectId {
        SubjectId::from_bytes([1; 16])
    }

    fn subject_two() -> SubjectId {
        SubjectId::from_bytes([2; 16])
    }

    #[test]
    fn a_hold_is_found_by_the_consult_an_erasure_runs() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        assert!(legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Subject(subject_one()),
            "alice",
            "case-1",
            7
        )
        .unwrap());
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let holds = legal_holds_covering(&rtxn, scope(), subject_one()).unwrap();
        assert_eq!(holds.len(), 1);
        assert_eq!(holds[0].set_by, "alice");
        assert_eq!(holds[0].set_at_unix_ms, 7);
        assert!(legal_holds_covering(&rtxn, scope(), subject_two())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_space_wide_hold_covers_every_subject_in_the_space() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Space,
            "alice",
            "case-1",
            7,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        for subject in [subject_one(), subject_two()] {
            let holds = legal_holds_covering(&rtxn, scope(), subject).unwrap();
            assert_eq!(holds[0].covers, HoldScope::Space);
        }
    }

    #[test]
    fn re_placing_a_hold_does_not_rewrite_who_set_it() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        assert!(legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Subject(subject_one()),
            "first",
            "old",
            7
        )
        .unwrap());
        assert!(!legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Subject(subject_one()),
            "second",
            "new",
            8
        )
        .unwrap());
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let hold = &legal_holds_covering(&rtxn, scope(), subject_one()).unwrap()[0];
        assert_eq!(hold.set_by, "first");
        assert_eq!(hold.set_at_unix_ms, 7);
    }

    #[test]
    fn releasing_an_absent_hold_is_not_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        assert!(!legal_hold_release(&wtxn, scope(), HoldScope::Subject(subject_one())).unwrap());
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert!(legal_holds_covering(&rtxn, scope(), subject_one())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_released_hold_no_longer_refuses() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Subject(subject_one()),
            "alice",
            "case-1",
            7,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert!(!legal_holds_covering(&rtxn, scope(), subject_one())
            .unwrap()
            .is_empty());
        drop(rtxn);
        let wtxn = db.begin_write().unwrap();
        assert!(legal_hold_release(&wtxn, scope(), HoldScope::Subject(subject_one())).unwrap());
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        assert!(legal_holds_covering(&rtxn, scope(), subject_one())
            .unwrap()
            .is_empty());
    }

    #[test]
    fn a_consult_against_a_store_that_never_held_a_hold_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        assert_eq!(
            legal_holds_covering(&rtxn, scope(), subject_one()).unwrap(),
            Vec::new()
        );
    }

    #[test]
    fn the_space_wide_hold_is_reported_before_a_subject_hold() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Subject(subject_one()),
            "subject",
            "narrow",
            2,
        )
        .unwrap();
        legal_hold_set(
            &wtxn,
            namespace(),
            scope(),
            HoldScope::Space,
            "space",
            "broad",
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let holds = legal_holds_covering(&rtxn, scope(), subject_one()).unwrap();
        assert_eq!(holds[0].covers, HoldScope::Space);
        assert_eq!(holds[1].covers, HoldScope::Subject(subject_one()));
    }
}
