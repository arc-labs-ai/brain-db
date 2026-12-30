//! A space-key rotation, as one WAL operation.
//!
//! A space's key is also its name-tag MAC key, so rotating it re-keys every
//! entity name, alias, stated alias, subject name, description key and
//! open-reference key in the space ([`super::reindex`]). The keystore holds
//! the key and this store holds the tags; a rotation keeps the two on one
//! generation through these guarantees:
//!
//! - **G1 — one logged record.** A rotation is staged in the keystore (the
//!   next generation sealed and persisted beside the active one, under a
//!   fresh [`RotationId`]) and then logged as one `SpaceKeyRotation` WAL
//!   record carrying the space, the rotation id and the target generation —
//!   never key material. The record is appended and synced before any tag
//!   changes — it applies only at the [`DurableLsn`] the WAL answered for it
//!   — and takes its own WAL position: it orders with every other write in
//!   the space and applies to an idle space, including one whose last frame
//!   settled empty. The space's write lane is what stages, logs and applies
//!   a live rotation, through the same WAL and the same commit watermark as
//!   every other write of the space.
//! - **G2 — idempotent, deterministic apply.** Applying the record re-keys
//!   every binding from the active to the staged key and publishes them at
//!   the record's own position, together with the space's tag generation
//!   `(to_generation, rotation)`, in one durable commit; then the keystore
//!   activates the staged generation. A record whose tag generation is
//!   already stored re-activates idempotently and changes no row; a record
//!   whose rotation is no longer staged (abandoned or superseded) changes
//!   nothing. A crash before the apply, during it, between the index commit
//!   and the activation, or after both converges to one state on replay.
//! - **G3 — key and index never disagree.** The index commit is durable
//!   before the keystore activates, so the keystore is never ahead of the
//!   index. WAL replay applies every logged rotation through
//!   [`LoggedSpaceKeyRotation::apply`]. Whoever opens the space after
//!   replay calls [`reconcile_space_key_rotation`] before admitting reads or
//!   writes, which settles a staged rotation the log no longer needs:
//!   activated when the index is on it, abandoned when no applied record
//!   reached it.
//!   Either the old generation stays fully active or the new one becomes so;
//!   never neither.
//! - **G4 — every tag under its snapshot's generation.** Each snapshot
//!   records the generation its tags are keyed under ([`TagSnapshot`]), and
//!   every tag a read or a write computes is computed under that generation
//!   — the keystore serves the active, the staged and the just-retired
//!   generation's tag key. A snapshot taken before the index commit keeps
//!   finding every entity by every name and alias after the activation; a
//!   write after the index commit computes its tags under the new
//!   generation, with the staged key until the activation, and resolves to
//!   the entity the index holds. An activation that fails after the index
//!   commit ([`SpaceKeyRotationError::ActivationPending`]) therefore leaves
//!   no lookup missing and no write duplicating; reconciling activates it
//!   later. A rotation whose re-key would put two entities on one identity
//!   tag is refused and its staged generation abandoned; the space stays on
//!   its old key.
//! - **G5 — one rotation at a time.** A space holds at most one staged
//!   rotation; staging another while one is incomplete is refused with
//!   [`KeystoreError::RotationPending`] until it is applied or reconciled.
//!   Staging, applying and reconciling each hold the space's
//!   [`RotationTurn`] from the custody's [`RotationTurns`]; a staged
//!   rotation keeps its turn until its apply finishes, so a reconcile can
//!   never abandon a rotation another holder is logging or applying — it is
//!   refused with [`SpaceKeyRotationError::InFlight`].
//! - **G6 — a purged space's rotation is void.** A record whose space key
//!   was destroyed names an effect nothing can produce again: replay
//!   consumes its position and changes nothing
//!   ([`RotationApplied::SpaceKeyDestroyed`]). A store with no custody for
//!   the record's space is a different case, and stops recovery.

use brain_crypto::{
    KeystoreError, Rotated, RotationCompletion, RotationId, RotationTagKeys, StagedRotation,
};
use std::collections::HashSet;
use std::sync::Arc;

use brain_storage::wal::record::{DurableLsn, Lsn};
use parking_lot::Mutex;
use redb::{ReadTransaction, ReadableTable, TableDefinition, TableError, WriteTransaction};

use super::ops::EntityOpError;
use super::reindex::rekey_space_tags;
pub use super::reindex::RekeyedTags;
use crate::db::MetadataDb;
use crate::space_stats::StatementWriteTransaction;
use crate::tables::entity_mention::{SubjectDataKeys, TagGeneration};
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::space::space_key;

/// The tag generation each space's entity tags are keyed under, and the
/// rotation that put them there. A space with no row has applied no
/// rotation.
const ENTITY_TAG_GENERATIONS: TableDefinition<[u8; 20], ([u8; 16], u32)> =
    TableDefinition::new("entity_tag_generations");

/// The rotation turns of every space one key source keys: at most one
/// holder per space stages, applies or reconciles its rotation at a time.
/// Clones share the turns.
#[derive(Clone, Default)]
pub struct RotationTurns {
    held: Arc<Mutex<HashSet<RowScope>>>,
}

impl std::fmt::Debug for RotationTurns {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RotationTurns")
            .field("held", &self.held.lock().len())
            .finish()
    }
}

impl RotationTurns {
    /// Take `scope`'s turn.
    ///
    /// # Errors
    /// [`SpaceKeyRotationError::InFlight`] while another holder has it.
    pub fn take(&self, scope: RowScope) -> Result<RotationTurn, SpaceKeyRotationError> {
        if !self.held.lock().insert(scope) {
            return Err(SpaceKeyRotationError::InFlight(scope));
        }
        Ok(RotationTurn {
            held: Arc::clone(&self.held),
            scope,
        })
    }
}

/// One space's rotation turn; the next holder may take it once this drops.
#[derive(Debug)]
pub struct RotationTurn {
    held: Arc<Mutex<HashSet<RowScope>>>,
    scope: RowScope,
}

impl Drop for RotationTurn {
    fn drop(&mut self) {
        self.held.lock().remove(&self.scope);
    }
}

/// One space's key, as a rotation sees it: the keystore, bound to the
/// space it keys.
pub trait SpaceKeyCustody: Send + Sync {
    /// The space this custody keys. A record for any other space is refused.
    fn scope(&self) -> RowScope;

    /// The rotation turns of the key source this custody belongs to.
    fn turns(&self) -> &RotationTurns;

    /// Stage the next generation; see
    /// [`brain_crypto::Keystore::stage_space_key_rotation`].
    ///
    /// # Errors
    /// [`KeystoreError::RotationPending`] while a rotation is staged.
    fn stage(&self) -> Result<StagedRotation, KeystoreError>;

    /// The staged rotation, if one is not complete.
    fn staged(&self) -> Option<StagedRotation>;

    /// The generation the space's key is on, or `None` without a live key.
    fn active_generation(&self) -> Option<u32>;

    /// The active and the staged name-tag MAC keys of `rotation`.
    ///
    /// # Errors
    /// [`KeystoreError::RotationNotStaged`] unless exactly that rotation is
    /// staged on top of the generation before `to_generation`.
    fn tag_keys(
        &self,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationTagKeys, KeystoreError>;

    /// Run `publish`, then activate `rotation`, holding the key source
    /// exclusively across both, so no staging or abandonment interleaves
    /// between the index commit and the activation. The hold spans
    /// `publish`'s durable commit and the keystore's own durable write, and
    /// blocks every tag and key read of the space for that long. `publish`
    /// failing activates nothing.
    ///
    /// # Errors
    /// `publish`'s error, or the keystore's.
    fn activate(
        &self,
        rotation: RotationId,
        to_generation: u32,
        publish: &mut dyn FnMut() -> Result<(), SpaceKeyRotationError>,
    ) -> Result<RotationCompletion, SpaceKeyRotationError>;

    /// Drop `rotation` if it is staged. Returns whether it was.
    ///
    /// # Errors
    /// [`KeystoreError::State`] when the drop cannot be made durable.
    fn abandon(&self, rotation: RotationId) -> Result<bool, KeystoreError>;

    /// Stop serving the generation the last activation retired. A snapshot
    /// still on it is refused from then on, never answered under another
    /// key.
    fn drop_retired(&self);

    /// The subject keys the space's mentions open under while re-keying.
    fn mentions(&self) -> &dyn SubjectDataKeys;
}

/// The store a space's tags live in, as a rotation writes it.
pub trait RotationStore {
    /// A write transaction of the store, proven to still own the space.
    /// Dropping it writes nothing.
    ///
    /// # Errors
    /// The store's refusal: it no longer owns the space, or it is unavailable.
    fn write_txn(&self) -> Result<StatementWriteTransaction, SpaceKeyRotationError>;
}

impl RotationStore for MetadataDb {
    fn write_txn(&self) -> Result<StatementWriteTransaction, SpaceKeyRotationError> {
        Ok(self.statement_write_txn()?)
    }
}

/// Why a rotation did not apply.
#[derive(Debug, thiserror::Error)]
pub enum SpaceKeyRotationError {
    #[error(transparent)]
    Keystore(#[from] KeystoreError),
    #[error(transparent)]
    Entity(#[from] EntityOpError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    Table(#[from] TableError),
    #[error(transparent)]
    Transaction(#[from] redb::TransactionError),
    #[error(transparent)]
    Commit(#[from] redb::CommitError),
    /// The store refused the write: it no longer owns the space, or it is
    /// unavailable.
    #[error("the space's store refused the rotation: {0}")]
    Store(String),
    /// Another holder is staging, applying or reconciling a rotation of the
    /// space; nothing changed.
    #[error("a rotation of {0:?} is in flight")]
    InFlight(RowScope),
    /// The record names a space this custody does not key.
    #[error("rotation record for {record:?} reached the custody of {custody:?}")]
    ForeignScope { custody: RowScope, record: RowScope },
    /// The re-key would put two entities on one identity tag, which is a
    /// merge and not a rotation. The staged generation was abandoned and the
    /// space keeps its key.
    #[error("rotation {rotation} refused, the space keeps its key: {source}")]
    Refused {
        rotation: RotationId,
        #[source]
        source: EntityOpError,
    },
    /// The index committed the rotation and the keystore did not activate
    /// it. Every tag keeps computing under the index's generation, with the
    /// staged key, so the space keeps resolving;
    /// [`reconcile_space_key_rotation`] activates it.
    #[error("rotation {rotation} is applied to the index and not yet activated")]
    ActivationPending {
        rotation: RotationId,
        #[source]
        source: KeystoreError,
    },
    /// The stored state contradicts the log: a record that skips a
    /// generation, or a keystore ahead of the index.
    #[error("rotation {rotation} to generation {to_generation} contradicts the store: {detail}")]
    Inconsistent {
        rotation: RotationId,
        to_generation: u32,
        detail: &'static str,
    },
}

/// What applying a logged rotation did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RotationApplied {
    /// The tags were re-keyed and the staged generation activated.
    Rotated { rotated: Rotated, tags: RekeyedTags },
    /// The tags were already on this rotation; the keystore was activated if
    /// it was not, and no row changed.
    AlreadyApplied(RotationCompletion),
    /// The record names a rotation that is no longer staged and that the
    /// index never reached: abandoned or superseded. Nothing changed.
    Void,
    /// The record's space key was destroyed by a purge, so its effect can
    /// never be produced. Its position is consumed and nothing changed.
    SpaceKeyDestroyed,
}

/// What reconciling a staged rotation after recovery did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotationReconciled {
    /// No rotation was staged.
    Nothing,
    /// The index was already on the staged rotation; it is now active.
    Activated(RotationCompletion),
    /// No applied record reached the staged rotation; it was dropped and the
    /// space stays on its active generation.
    Abandoned(StagedRotation),
}

/// A rotation staged in the keystore and not yet logged. It holds its
/// space's rotation turn until its apply finishes.
#[derive(Debug)]
pub struct StagedSpaceKeyRotation {
    scope: RowScope,
    rotation: RotationId,
    to_generation: u32,
    turn: RotationTurn,
}

impl StagedSpaceKeyRotation {
    /// Stage the next generation of `custody`'s space.
    ///
    /// # Errors
    /// [`SpaceKeyRotationError::InFlight`] while another holder has the
    /// space's turn; [`KeystoreError::RotationPending`] while another
    /// rotation is staged; the keystore's errors otherwise.
    pub fn stage(custody: &dyn SpaceKeyCustody) -> Result<Self, SpaceKeyRotationError> {
        let scope = custody.scope();
        let turn = custody.turns().take(scope)?;
        let staged = custody.stage()?;
        Ok(Self {
            scope,
            rotation: staged.rotation,
            to_generation: staged.to_generation,
            turn,
        })
    }

    /// The staged rotation.
    #[must_use]
    pub fn rotation(&self) -> RotationId {
        self.rotation
    }

    /// The generation the rotation activates.
    #[must_use]
    pub fn target_generation(&self) -> u32 {
        self.to_generation
    }

    /// The space whose key rotates.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        self.scope
    }

    /// The rotation once the WAL has appended and synced its record at
    /// `logged`, stamped `at`.
    #[must_use]
    pub fn logged(self, logged: DurableLsn, at: u64) -> LoggedSpaceKeyRotation {
        LoggedSpaceKeyRotation {
            scope: self.scope,
            rotation: self.rotation,
            to_generation: self.to_generation,
            lsn: logged.lsn(),
            at,
            turn: Some(self.turn),
        }
    }
}

/// A rotation whose record is durable at a WAL position.
#[derive(Debug)]
pub struct LoggedSpaceKeyRotation {
    scope: RowScope,
    rotation: RotationId,
    to_generation: u32,
    lsn: Lsn,
    at: u64,
    /// The turn its staging took; a replayed record takes its turn as it
    /// applies.
    turn: Option<RotationTurn>,
}

/// A logged rotation that names a generation no rotation reaches: a space
/// is minted on its first generation, so a rotation always targets a later
/// one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("a rotation targets generation {0}, which no rotation reaches")]
pub struct UnreachableGeneration(pub u32);

impl LoggedSpaceKeyRotation {
    /// The rotation a record read back from the WAL names, at the position
    /// `logged` the log holds it at, stamped `at`.
    ///
    /// # Errors
    /// [`UnreachableGeneration`] for a target generation no rotation reaches.
    pub fn replayed(
        scope: RowScope,
        rotation: RotationId,
        to_generation: u32,
        logged: DurableLsn,
        at: u64,
    ) -> Result<Self, UnreachableGeneration> {
        if to_generation <= TagGeneration::FIRST.get() {
            return Err(UnreachableGeneration(to_generation));
        }
        Ok(Self {
            scope,
            rotation,
            to_generation,
            lsn: logged.lsn(),
            at,
            turn: None,
        })
    }

    /// The space whose key rotates.
    #[must_use]
    pub fn scope(&self) -> RowScope {
        self.scope
    }

    /// The rotation this record applies.
    #[must_use]
    pub fn rotation(&self) -> RotationId {
        self.rotation
    }

    /// The record's WAL position.
    #[must_use]
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }

    /// The generation this record activates.
    #[must_use]
    pub fn target_generation(&self) -> u32 {
        self.to_generation
    }

    /// Apply the record: re-key and publish every binding at the record's
    /// position, store the space's tag generation, commit durably and
    /// activate the staged generation. Idempotent; see the module guarantees.
    ///
    /// # Errors
    /// [`SpaceKeyRotationError::Refused`] when the re-key would merge two
    /// entities — the staged generation is then abandoned and the record's
    /// position consumed; [`SpaceKeyRotationError::Inconsistent`] when the
    /// store contradicts the log; [`SpaceKeyRotationError::InFlight`] for a
    /// replayed record while another holder has the space's turn; storage
    /// and keystore errors, after which the record applies again on replay.
    pub fn apply(
        &self,
        store: &dyn RotationStore,
        custody: &dyn SpaceKeyCustody,
    ) -> Result<RotationApplied, SpaceKeyRotationError> {
        let scope = self.scope();
        if custody.scope() != scope {
            return Err(SpaceKeyRotationError::ForeignScope {
                custody: custody.scope(),
                record: scope,
            });
        }
        let _turn = match self.turn {
            Some(_) => None,
            None => Some(custody.turns().take(scope)?),
        };
        let rotation = self.rotation();
        let to = self.target_generation();
        let target = TagGeneration::from_keystore(to);
        let txn = store.write_txn()?;
        match txn.applied_rotation(scope)? {
            Some(applied) if applied.generation >= target => {
                advance_next_lsn(&txn, self.lsn)?;
                txn.commit_durable()?;
                if applied
                    == (AppliedRotation {
                        generation: target,
                        rotation,
                    })
                {
                    return match custody.activate(rotation, to, &mut || Ok(())) {
                        Ok(completion) => Ok(RotationApplied::AlreadyApplied(completion)),
                        Err(error) if destroyed(&error) => Ok(RotationApplied::SpaceKeyDestroyed),
                        Err(error) => Err(error),
                    };
                }
                return Ok(RotationApplied::Void);
            }
            Some(applied) if applied.generation.get().checked_add(1) != Some(to) => {
                return Err(self.inconsistent("the record skips a tag generation"));
            }
            _ => {}
        }
        let keys = match custody.tag_keys(rotation, to) {
            Ok(keys) => keys,
            Err(KeystoreError::RotationNotStaged { .. }) => {
                if custody
                    .active_generation()
                    .is_some_and(|active| active >= to)
                {
                    return Err(self.inconsistent("the keystore is ahead of the tag index"));
                }
                advance_next_lsn(&txn, self.lsn)?;
                txn.commit_durable()?;
                return Ok(RotationApplied::Void);
            }
            Err(KeystoreError::SpaceKeyDestroyed { .. }) => {
                advance_next_lsn(&txn, self.lsn)?;
                txn.commit_durable()?;
                return Ok(RotationApplied::SpaceKeyDestroyed);
            }
            Err(error) => return Err(error.into()),
        };
        put_applied_rotation(
            &txn,
            scope,
            AppliedRotation {
                generation: target,
                rotation,
            },
        )?;
        let rekeyed = txn.with_graph_versions(scope, EntityOpError::from, |txn| {
            rekey_space_tags(txn, scope, custody.mentions(), &keys.old, &keys.new)
        });
        let tags = match rekeyed {
            Ok(tags) => tags,
            Err(source) if refuses_rotation(&source) => {
                drop(txn);
                custody.abandon(rotation)?;
                let txn = store.write_txn()?;
                advance_next_lsn(&txn, self.lsn)?;
                txn.commit_durable()?;
                return Err(SpaceKeyRotationError::Refused { rotation, source });
            }
            Err(error) => return Err(error.into()),
        };
        txn.stage_statement_publication(scope, self.lsn, 0, self.at, Some(custody.mentions()))?;
        advance_next_lsn(&txn, self.lsn)?;
        let mut pending = Some(txn);
        let activated = custody.activate(rotation, to, &mut || {
            if let Some(txn) = pending.take() {
                txn.commit_durable()?;
            }
            Ok(())
        });
        let completion = match activated {
            Ok(completion) => completion,
            Err(SpaceKeyRotationError::Keystore(source)) if pending.is_none() => {
                return Err(SpaceKeyRotationError::ActivationPending { rotation, source });
            }
            Err(error) => return Err(error),
        };
        match completion {
            RotationCompletion::Activated(rotated) => {
                Ok(RotationApplied::Rotated { rotated, tags })
            }
            RotationCompletion::AlreadyActive { .. } => {
                Err(self.inconsistent("the keystore is ahead of the tag index"))
            }
        }
    }

    fn inconsistent(&self, detail: &'static str) -> SpaceKeyRotationError {
        SpaceKeyRotationError::Inconsistent {
            rotation: self.rotation(),
            to_generation: self.target_generation(),
            detail,
        }
    }
}

/// Settle `custody`'s staged rotation: activate it when the index is on
/// it, abandon it when no applied record reached it. An activation here
/// also stops serving the generation it retired, so a snapshot taken before
/// the reconciliation is refused rather than answered. Whoever opens the
/// space calls it once the WAL has been replayed and before the space admits
/// reads or writes. It holds the space's rotation turn throughout.
///
/// # Errors
/// [`SpaceKeyRotationError::InFlight`] while a staged rotation's holder is
/// logging or applying it; storage and keystore errors. The rotation then
/// stays staged.
pub fn reconcile_space_key_rotation(
    store: &dyn RotationStore,
    custody: &dyn SpaceKeyCustody,
) -> Result<RotationReconciled, SpaceKeyRotationError> {
    let _turn = custody.turns().take(custody.scope())?;
    let Some(staged) = custody.staged() else {
        return Ok(RotationReconciled::Nothing);
    };
    let applied = {
        let txn = store.write_txn()?;
        let applied = txn.applied_rotation(custody.scope())?;
        drop(txn);
        applied
    };
    if applied
        == Some(AppliedRotation {
            generation: TagGeneration::from_keystore(staged.to_generation),
            rotation: staged.rotation,
        })
    {
        let completion = custody.activate(staged.rotation, staged.to_generation, &mut || Ok(()))?;
        custody.drop_retired();
        return Ok(RotationReconciled::Activated(completion));
    }
    custody.abandon(staged.rotation)?;
    Ok(RotationReconciled::Abandoned(staged))
}

/// The rotation a space's tags were last re-keyed by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AppliedRotation {
    generation: TagGeneration,
    rotation: RotationId,
}

impl AppliedRotation {
    /// The generation the rotation activated.
    #[must_use]
    pub fn generation(&self) -> TagGeneration {
        self.generation
    }

    /// The rotation.
    #[must_use]
    pub fn rotation(&self) -> RotationId {
        self.rotation
    }
}

/// A snapshot of the store a space's tag generation is read from: a read or
/// a write transaction. Every tag computed for a snapshot is computed under
/// the generation it records.
pub trait TagSnapshot {
    /// The rotation `scope`'s tags were last re-keyed by in this snapshot,
    /// or `None` when no rotation has applied.
    ///
    /// # Errors
    /// Storage errors.
    fn applied_rotation(&self, scope: RowScope) -> Result<Option<AppliedRotation>, TableError>;

    /// The generation `scope`'s tags are keyed under in this snapshot.
    ///
    /// # Errors
    /// Storage errors.
    fn tag_generation(&self, scope: RowScope) -> Result<TagGeneration, TableError> {
        Ok(self
            .applied_rotation(scope)?
            .map_or(TagGeneration::FIRST, |applied| applied.generation))
    }
}

impl TagSnapshot for ReadTransaction {
    fn applied_rotation(&self, scope: RowScope) -> Result<Option<AppliedRotation>, TableError> {
        match self.open_table(ENTITY_TAG_GENERATIONS) {
            Ok(table) => Ok(read_applied_rotation(&table, scope)?),
            Err(TableError::TableDoesNotExist(_)) => Ok(None),
            Err(error) => Err(error),
        }
    }
}

impl TagSnapshot for WriteTransaction {
    fn applied_rotation(&self, scope: RowScope) -> Result<Option<AppliedRotation>, TableError> {
        Ok(read_applied_rotation(
            &self.open_table(ENTITY_TAG_GENERATIONS)?,
            scope,
        )?)
    }
}

/// Drop a purged space's tag generation.
///
/// # Errors
/// Storage errors.
pub fn purge_tag_generation(
    txn: &WriteTransaction,
    scope: RowScope,
) -> Result<(), SpaceKeyRotationError> {
    txn.open_table(ENTITY_TAG_GENERATIONS)?
        .remove(space_key(scope.namespace_id, scope.space_id_bytes))?;
    Ok(())
}

/// The one decoder of a space's tag-generation row.
fn read_applied_rotation(
    table: &impl ReadableTable<[u8; 20], ([u8; 16], u32)>,
    scope: RowScope,
) -> Result<Option<AppliedRotation>, redb::StorageError> {
    Ok(table
        .get(space_key(scope.namespace_id, scope.space_id_bytes))?
        .map(|row| {
            let (rotation, generation) = row.value();
            AppliedRotation {
                generation: TagGeneration::from_keystore(generation),
                rotation: RotationId::from_bytes(rotation),
            }
        }))
}

fn put_applied_rotation(
    txn: &WriteTransaction,
    scope: RowScope,
    applied: AppliedRotation,
) -> Result<(), SpaceKeyRotationError> {
    txn.open_table(ENTITY_TAG_GENERATIONS)?.insert(
        space_key(scope.namespace_id, scope.space_id_bytes),
        (*applied.rotation.as_bytes(), applied.generation.get()),
    )?;
    Ok(())
}

/// Moves the store's next LSN past the record; it never moves back.
fn advance_next_lsn(txn: &WriteTransaction, lsn: Lsn) -> Result<(), SpaceKeyRotationError> {
    let mut table = txn.open_table(NEXT_LSN_TABLE)?;
    let current = table.get(&())?.map_or(0, |value| value.value());
    table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    Ok(())
}

/// A re-key refusal that is a decision about the data, not a fault: two
/// entities would share one identity tag.
fn refuses_rotation(error: &EntityOpError) -> bool {
    matches!(error, EntityOpError::DuplicateNameTag { .. })
}

/// A keystore answer that the record's space was purged.
fn destroyed(error: &SpaceKeyRotationError) -> bool {
    matches!(
        error,
        SpaceKeyRotationError::Keystore(KeystoreError::SpaceKeyDestroyed { .. })
    )
}
