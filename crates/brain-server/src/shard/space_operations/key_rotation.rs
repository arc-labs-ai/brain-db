//! Rotating one space generation's root key, as a write of the space's lane.
//!
//! The generation root is the key everything the generation stores is
//! protected by, and a rotation treats each protected thing by how it
//! depends on the root:
//!
//! - **Name tags** — entity names, aliases, stated aliases, subject names,
//!   key words, description and open-reference keys — are MACs under a key
//!   derived from the root generation itself. A rotation re-keys every one
//!   of them under the staged generation and publishes them at the record's
//!   position, so a tag computed with the old generation's key matches
//!   nothing once the rotation activates.
//! - **Payload keys** — every subject's data key and the space payload key —
//!   are wrapped beneath the root. Activation rewraps each under the new
//!   generation with its material unchanged, so every sealed payload, mention,
//!   statement, vector, lexical posting, digest and provider credential
//!   opens as before and nothing is re-encrypted. A subject's key still dies
//!   with that subject's erasure, and every key dies with the root's
//!   destruction.
//!
//! What a rotation does **not** revoke: a data key read out before the
//! rotation keeps opening every payload already sealed under it, because its
//! material is unchanged, and a root generation leaked before the rotation
//! still unwraps every data key it wrapped then. A rotation stops a leaked
//! root from computing or matching the space's name tags from then on. Only a
//! subject's erasure revokes that subject's payloads, and only the space's
//! purge revokes the whole space.
//!
//! The order is the keystore's stage, then one synced `SpaceKeyRotation` WAL
//! record carrying no key material, then the apply that re-keys and
//! publishes the tags at the record's position, then the activation. The
//! lane runs it in the space's write order. A generation that opens with a
//! rotation still staged settles it before it serves: activated when its
//! tags are on it, abandoned when no applied record reached it.

use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, RequestId, SpaceId};
use brain_crypto::{
    FileReplica, GenerationBindingId, KeystoreError, RotationCompletion, RotationId,
    RotationTagKeys, StagedRotation,
};
use brain_metadata::entity::rotation::{
    reconcile_space_key_rotation, LoggedSpaceKeyRotation, RotationApplied, RotationReconciled,
    RotationStore, RotationTurns, SpaceKeyCustody, SpaceKeyRotationError, StagedSpaceKeyRotation,
    UnreachableGeneration,
};
use brain_metadata::{
    GenerationKeyError, GenerationReadKeys, GenerationRootKeys, RowScope, SpacePlacement,
    StatementWriteTransaction, SubjectDataKeys,
};
use brain_ops::writer::WalSinkError;
use brain_ops::OpError;
use brain_planner::executor::{ResidentSpaceRecords, ResidentSpaceUse};
use brain_storage::wal::payload::SpaceKeyRotationPayload;
use brain_storage::wal::DurableLsn;
use brain_storage::SpaceIdentity;

use super::custody::{CustodyError, NamespaceCustody};
use super::errors::custody_refusal;
use super::registry::{JobClass, SlotKey};
use super::writes::{
    apply_failed, unresolved, Effect, LaneCtx, LaneReply, SlotJob, SlotWrite, Stage, StageError,
};
use super::{now_unix_nanos, unavailable, SpaceOperations};

/// One generation's root key as the custody its rotations run through.
/// Every keystore access takes the namespace custody's exclusive hold for
/// that access only, and the time it is held is counted.
pub struct GenerationKeyCustody<'a> {
    custody: &'a NamespaceCustody,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
    scope: RowScope,
    keys: &'a GenerationReadKeys,
    held_nanos: AtomicU64,
}

impl<'a> GenerationKeyCustody<'a> {
    /// The custody of the root `keys` were opened under, in the namespace
    /// `custody` keys.
    #[must_use]
    pub fn new(custody: &'a NamespaceCustody, keys: &'a GenerationReadKeys) -> Self {
        let identity = keys.identity();
        Self {
            custody,
            identity,
            binding: keys.binding(),
            scope: RowScope::new(custody.local_namespace(), identity.space()),
            keys,
            held_nanos: AtomicU64::new(0),
        }
    }

    /// How long this custody has held the namespace keystore exclusively.
    #[must_use]
    pub fn held(&self) -> Duration {
        Duration::from_nanos(self.held_nanos.load(Ordering::Relaxed))
    }

    fn root<T>(
        &self,
        access: impl FnOnce(
            &mut GenerationRootKeys<'_, Arc<FileReplica>>,
        ) -> Result<T, GenerationKeyError>,
    ) -> Result<T, KeystoreError> {
        self.custody
            .write(|keystore, ring| {
                let held = Instant::now();
                let answer = GenerationRootKeys::new(self.identity, keystore, ring)
                    .and_then(|mut root| access(&mut root));
                let nanos = u64::try_from(held.elapsed().as_nanos()).unwrap_or(u64::MAX);
                self.held_nanos.fetch_add(nanos, Ordering::Relaxed);
                answer
            })
            .map_err(keystore_refusal)
    }
}

/// A custody refusal as the keystore error a rotation reports: the
/// keystore's own error when it refused, otherwise a state error naming the
/// custody fault.
fn keystore_refusal(error: CustodyError) -> KeystoreError {
    match error {
        CustodyError::Key(GenerationKeyError::Custody(error))
        | CustodyError::Uncertain(GenerationKeyError::Custody(error)) => error,
        other => KeystoreError::State {
            path: PathBuf::from("generation custody"),
            source: std::io::Error::other(other.to_string()),
        },
    }
}

impl SpaceKeyCustody for GenerationKeyCustody<'_> {
    fn scope(&self) -> RowScope {
        self.scope
    }

    fn turns(&self) -> &RotationTurns {
        self.custody.rotation_turns()
    }

    fn stage(&self) -> Result<StagedRotation, KeystoreError> {
        self.root(|root| root.stage_rotation())
    }

    fn staged(&self) -> Option<StagedRotation> {
        self.root(|root| Ok(root.staged_rotation())).ok().flatten()
    }

    fn active_generation(&self) -> Option<u32> {
        self.root(|root| root.root_generation(self.binding)).ok()
    }

    fn tag_keys(
        &self,
        rotation: RotationId,
        to_generation: u32,
    ) -> Result<RotationTagKeys, KeystoreError> {
        self.root(|root| root.rotation_tag_keys(rotation, to_generation))
    }

    /// Holds the namespace custody exclusively across `publish`'s durable
    /// commit and the keystore's own durable write: every key access of the
    /// namespace waits for both.
    fn activate(
        &self,
        rotation: RotationId,
        to_generation: u32,
        publish: &mut dyn FnMut() -> Result<(), SpaceKeyRotationError>,
    ) -> Result<RotationCompletion, SpaceKeyRotationError> {
        let completion = self.root(|root| match publish() {
            Ok(()) => root.complete_rotation(rotation, to_generation).map(Ok),
            Err(refusal) => Ok(Err(refusal)),
        })??;
        if let RotationCompletion::Activated(rotated) = &completion {
            self.keys.retain_tag_generations(rotated.from_generation);
        }
        Ok(completion)
    }

    fn abandon(&self, rotation: RotationId) -> Result<bool, KeystoreError> {
        self.root(|root| root.abandon_rotation(rotation))
    }

    fn drop_retired(&self) {
        let active = self.root(|root| {
            root.drop_retired_generation();
            root.root_generation(self.binding)
        });
        if let Ok(active) = active {
            self.keys.retain_tag_generations(active);
        }
    }

    fn mentions(&self) -> &dyn SubjectDataKeys {
        self.keys
    }
}

/// The live generation's records, as a rotation writes them: every write
/// transaction is proven to still own the active placement.
struct LaneStore<'a> {
    records: &'a ResidentSpaceUse,
    placement: SpacePlacement,
}

impl RotationStore for LaneStore<'_> {
    fn write_txn(&self) -> Result<StatementWriteTransaction, SpaceKeyRotationError> {
        self.records.commit_with_records(
            self.placement,
            |refusal| SpaceKeyRotationError::Store(refusal.to_string()),
            |_, txn| Ok(txn),
        )
    }
}

/// The rotation a record read back from the WAL names, at the position the
/// log holds it at.
///
/// # Errors
/// [`UnreachableGeneration`] for a record that targets the first generation.
pub fn logged_rotation(
    namespace: NamespaceId,
    record: &SpaceKeyRotationPayload,
    lsn: DurableLsn,
) -> Result<LoggedSpaceKeyRotation, UnreachableGeneration> {
    LoggedSpaceKeyRotation::replayed(
        RowScope::new(namespace, record.identity().space()),
        RotationId::from_bytes(record.rotation()),
        record.target_generation(),
        lsn,
        record.at_unix_nanos(),
    )
}

/// Settle the rotation a generation still holds staged as it opens, before
/// it serves: activated when its tags are on it, abandoned when no applied
/// record reached it. It takes the space's rotation turn, so it never
/// settles a rotation a lane is logging or applying.
///
/// # Errors
/// [`SpaceKeyRotationError::InFlight`] while another holder has the turn;
/// the store's or the keystore's refusal. The generation then does not open.
pub fn settle_staged_rotation(
    custody: &NamespaceCustody,
    keys: &GenerationReadKeys,
    records: &ResidentSpaceUse,
    placement: SpacePlacement,
) -> Result<RotationReconciled, SpaceKeyRotationError> {
    let custody = GenerationKeyCustody::new(custody, keys);
    if custody.staged().is_none() {
        return Ok(RotationReconciled::Nothing);
    }
    let reconciled = reconcile_space_key_rotation(&LaneStore { records, placement }, &custody)?;
    match reconciled {
        RotationReconciled::Activated(_) => tracing::info!(
            generation = %keys.identity().generation(),
            "space key rotation activated as its generation opened"
        ),
        RotationReconciled::Abandoned(staged) => tracing::info!(
            generation = %keys.identity().generation(),
            to_generation = staged.to_generation,
            "space key rotation no record reached was abandoned as its generation opened"
        ),
        RotationReconciled::Nothing => {}
    }
    Ok(reconciled)
}

/// Settle the rotation the generation `records` hold may still have staged,
/// as the generation opens and before it serves. A generation with nothing
/// staged opens no key.
///
/// # Errors
/// The custody's, the store's or the keystore's refusal; the generation then
/// does not open.
pub fn settle_opened_generation(
    custody: &NamespaceCustody,
    records: &ResidentSpaceRecords,
    placement: SpacePlacement,
    binding: GenerationBindingId,
) -> Result<(), OpError> {
    let identity = records.identity();
    let staged = custody
        .write(|keystore, ring| {
            Ok(GenerationRootKeys::new(identity, keystore, ring)?.staged_rotation())
        })
        .map_err(custody_refusal)?;
    if staged.is_none() {
        return Ok(());
    }
    let keys = custody
        .read_keys(identity, binding, NonZeroUsize::MIN)
        .map_err(|error| custody_refusal(custody.refusal(error)))?;
    let writer = records.try_write(identity).map_err(unavailable)?;
    settle_staged_rotation(custody, &keys, writer.resident(), placement).map_err(unavailable)?;
    Ok(())
}

/// A rotation of the space's generation root.
pub struct KeyRotationWrite;

/// A staged rotation waiting for its record's disposition.
pub struct PendingKeyRotation {
    staged: StagedSpaceKeyRotation,
    at: u64,
    request_id: RequestId,
    staged_at: Instant,
    custody_held: Duration,
}

/// What one rotation did, and what it held while doing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyRotation {
    applied: RotationApplied,
    lane_hold: Duration,
    custody_hold: Duration,
}

impl KeyRotation {
    /// What the apply did.
    #[must_use]
    pub fn applied(&self) -> &RotationApplied {
        &self.applied
    }

    /// How long the rotation held its space's lane: from its staging through
    /// its record's sync to the end of its apply.
    #[must_use]
    pub fn lane_hold(&self) -> Duration {
        self.lane_hold
    }

    /// How long the rotation held the namespace keystore exclusively, which
    /// every key access of the namespace waits behind.
    #[must_use]
    pub fn custody_hold(&self) -> Duration {
        self.custody_hold
    }
}

impl SlotJob for KeyRotationWrite {
    type Output = KeyRotation;

    fn into_write(self, reply: LaneReply<Self::Output>) -> SlotWrite {
        SlotWrite::KeyRotation(self, reply)
    }
}

impl SpaceOperations {
    /// Rotate the root key of the space `(namespace, space)` names, behind
    /// every write its lane already holds. Every other space keeps its key.
    /// Logs one summary of what it re-keyed and how long it held the lane
    /// and the namespace keystore.
    ///
    /// Refused with `Conflict` while an earlier rotation of the space is
    /// staged and not settled; refused with `Conflict`, the space keeping its
    /// key, when the re-key would put two entities on one identity tag;
    /// refused as space write backpressure when the lane cannot reach the
    /// rotation before `deadline`.
    pub async fn rotate_space_key(
        self: &Arc<Self>,
        namespace: NamespaceId,
        space: SpaceId,
        deadline: Instant,
    ) -> Result<KeyRotation, OpError> {
        let key = SlotKey::new(namespace, space)?;
        let started = Instant::now();
        let rotation = self
            .submit(key, KeyRotationWrite, JobClass::Foreground, Some(deadline))
            .await?;
        if let RotationApplied::Rotated { rotated, tags } = rotation.applied() {
            tracing::info!(
                from_generation = rotated.from_generation,
                to_generation = rotated.to_generation,
                entities_rekeyed = tags.rewritten,
                entities_collected = tags.collected.len(),
                data_keys_rewrapped = rotated.data_keys_rewrapped,
                rotation_ms = millis(started.elapsed()),
                lane_hold_ms = millis(rotation.lane_hold()),
                custody_hold_ms = millis(rotation.custody_hold()),
                "space key rotated"
            );
        }
        Ok(rotation)
    }
}

/// A duration as fractional milliseconds, for a log field.
fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

impl KeyRotationWrite {
    /// Stage the root's next generation and yield its record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<KeyRotation, PendingKeyRotation> {
        Self::try_stage(ctx).into()
    }

    fn try_stage(
        ctx: &mut LaneCtx<'_>,
    ) -> Result<Stage<KeyRotation, PendingKeyRotation>, StageError> {
        let staged_at = Instant::now();
        let custody = GenerationKeyCustody::new(ctx.custody(), ctx.keys());
        let staged = StagedSpaceKeyRotation::stage(&custody).map_err(|refusal| match refusal {
            SpaceKeyRotationError::Keystore(KeystoreError::RotationPending { .. })
            | SpaceKeyRotationError::InFlight(_) => {
                OpError::Conflict("an earlier key rotation of this space has not settled".into())
            }
            refusal => unavailable(refusal),
        })?;
        let at = now_unix_nanos()?;
        let payload = SpaceKeyRotationPayload::new(
            ctx.identity(),
            ctx.namespace(),
            *staged.rotation().as_bytes(),
            staged.target_generation(),
            at,
        )
        .map_err(unavailable)?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingKeyRotation {
                staged,
                at,
                request_id: RequestId::new(),
                staged_at,
                custody_held: custody.held(),
            },
        })
    }
}

impl PendingKeyRotation {
    /// Apply the rotation at its synced LSN. An unresolved append, or an
    /// apply that fails once the record synced, faults the space; the
    /// space's replay applies the record and its reopening settles the key.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        receipt: Result<DurableLsn, WalSinkError>,
    ) -> (Effect, Result<KeyRotation, OpError>) {
        let durable = match receipt {
            Ok(durable) => durable,
            Err(error) => return unresolved("space key rotation", self.request_id, error),
        };
        let lsn = durable.lsn();
        let custody = GenerationKeyCustody::new(ctx.custody(), ctx.keys());
        let store = LaneStore {
            records: ctx.records(),
            placement: ctx.placement(),
        };
        let applied = self.staged.logged(durable, self.at).apply(&store, &custody);
        let applied_at = Effect::Applied {
            lsn,
            lexical: Vec::new(),
        };
        match applied {
            Ok(applied) => (
                applied_at,
                Ok(KeyRotation {
                    applied,
                    lane_hold: self.staged_at.elapsed(),
                    custody_hold: self.custody_held + custody.held(),
                }),
            ),
            Err(SpaceKeyRotationError::Refused { source, .. }) => (
                applied_at,
                Err(OpError::Conflict(format!(
                    "the key rotation would merge entities, so the space keeps its key: {source}"
                ))),
            ),
            Err(cause) => {
                tracing::warn!(wal_lsn = lsn.raw(), error = %cause, "synced space key rotation needs replay");
                apply_failed(self.request_id, lsn)
            }
        }
    }
}
