//! Claims, graph writes and derivation on a space owner, and the spaces
//! awaiting derivation.

use std::collections::BTreeSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use brain_core::{
    EntityId, EntityTypeId, ExtractorId, MemoryId, MemoryKind, NamespaceId, RelationId, RequestId,
    SessionId, SpaceId, StatementId, StatementKind, SubjectId,
};
use brain_metadata::{
    derivation_pending_clear, derivation_pending_list, derivation_pending_mark,
    read_space_derivation_receipt, DerivationOrigin, DerivationSettlement, DerivedEntity,
    DerivedGraph, DerivedNode, DerivedRelation, QualifiedName, SpaceDerivation,
    SpaceDerivationApplied,
};
use brain_metadata::{GenerationRootKeys, SpaceClaim as GenerationClaim};
use brain_ops::handlers::statement::validate_statement_create_request;
use brain_ops::writer::{WalSink, WalSinkError};
use brain_ops::{OpError, RequestCaller};
use brain_planner::executor::ResidentSpaceUse;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EvidenceRefWire, StatementCreateRequest, StatementCreateResponse, StatementObjectWire,
    StatementValueWire,
};
use brain_storage::wal::{
    payload::{
        ClaimWriter, SpaceClaim as WalClaim, SpaceClaimPayload, SpaceClaimPayloadError,
        SpaceDerivationOrigin, SpaceDerivationPayload,
    },
    Lsn, WalRecord,
};
use brain_storage::SpaceIdentity;
use brain_workers::workers::{
    SpaceDerivationCommitted, SpaceDerivationInput, SpaceDerivationPortError, SpaceDerivationTarget,
};

use super::custody::CustodyError;
use super::errors::{
    claim_error, custody_refusal, derivation_error, invalid_field, invalid_graph, owner_busy,
    owner_faulted, port_error, port_owner_busy, port_unavailable, port_use_refusal, unavailable,
    use_refusal,
};
use super::{
    now_unix_nanos, owner_serves, ready_state, require_scope, take_ready, FaultedSpace,
    PendingClaim, PendingDerivation, ResidentState, SpaceOperations, SpaceOwner,
};

/// Spaces known to hold memories awaiting derivation. The durable record is
/// the hint in each namespace control store; this bounded set spares an
/// ENCODE a control-store commit once its space is marked.
#[derive(Default)]
pub struct PendingSpaces {
    loaded: bool,
    truncated: bool,
    spaces: BTreeSet<SpaceDerivationTarget>,
}

/// The most marked spaces the owner holds in memory.
const MAX_PENDING_SPACES: usize = 4096;

/// A derivation staged under the owner, waiting for its WAL append.
struct StagedDerivation {
    admission: u64,
    record: WalRecord,
}

/// A graph write either answers a recorded request or appends its record.
enum PreparedGraph {
    Repeat(Box<ResponseBody>),
    Append {
        staged: StagedDerivation,
        answer: GraphAnswer,
    },
}

/// Which id a committed graph write answers with.
#[derive(Clone, Copy)]
enum GraphAnswer {
    Entity,
    Relation,
}

enum PreparedClaim {
    Repeat(StatementCreateResponse),
    Append {
        admission: u64,
        record: WalRecord,
        response: StatementCreateResponse,
    },
}

impl SpaceOperations {
    /// Serve a STATEMENT_CREATE as a claim of the caller's generation. The WAL record is durable
    /// before the response, and a failed apply faults the owner until replay reconciles it.
    /// A claim is read only through its declared cell, so it has no keyword-index document.
    pub async fn write_claim(
        self: Arc<Self>,
        caller: RequestCaller,
        body: brain_protocol::envelope::request::RequestBody,
    ) -> Result<StatementCreateResponse, OpError> {
        let brain_protocol::envelope::request::RequestBody::StatementCreate(request) = body else {
            return Err(OpError::InvalidRequest(
                "a claim write is a STATEMENT_CREATE".into(),
            ));
        };
        caller.require(brain_metadata::api_keys::bits::ENCODE, "GRAPH_WRITE")?;
        require_scope(&caller)?;
        if request.act_as.is_some() {
            return Err(OpError::InvalidRequest(
                "act_as is not supported on exact-space STATEMENT_CREATE".into(),
            ));
        }
        let owner = self.clone();
        let prepared = glommio::executor()
            .spawn_blocking(move || owner.stage_claim(&caller, request))
            .await?;
        let (admission, record, response) = match prepared {
            PreparedClaim::Repeat(response) => return Ok(response),
            PreparedClaim::Append {
                admission,
                record,
                response,
            } => (admission, record, response),
        };
        let outcome = self.wal.append(record).await;
        glommio::executor()
            .spawn_blocking(move || self.finish_claim(admission, outcome))
            .await?;
        Ok(response)
    }

    fn stage_claim(
        &self,
        caller: &RequestCaller,
        request: StatementCreateRequest,
    ) -> Result<PreparedClaim, OpError> {
        validate_statement_create_request(&request)?;
        let writer = caller.claim_writer()?;
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        let ready = self.ready_for(&mut owner, namespace, caller.space_id)?;
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let request_id = RequestId::from(request.request_id);
        if request.request_id == [0; 16] {
            return Err(OpError::InvalidRequest(
                "STATEMENT_CREATE requires a nonzero request_id".into(),
            ));
        }
        let digest = claim_request_digest(&request, &writer);
        if let Some(receipt) = operation.claim_receipt(request_id).map_err(unavailable)? {
            if receipt.request_digest() == digest {
                return Ok(PreparedClaim::Repeat(claim_response(&receipt)));
            }
            return Err(OpError::Conflict(
                "STATEMENT_CREATE request_id was used with different inputs".into(),
            ));
        }
        let statement_id = StatementId::new();
        let (payload, claim) = claim_from_request(
            &request,
            identity,
            namespace,
            digest,
            statement_id,
            now_unix_nanos()?,
            writer,
        )?;
        let checked = operation.check_claim(&claim).map_err(claim_error)?;
        let admission = owner
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let record = payload.wal_record();
        let ready = take_ready(&mut owner.state);
        owner.last_admission = admission;
        owner.state = ResidentState::PendingClaim(PendingClaim {
            operation,
            claim,
            ready,
            admission,
            request_id,
        });
        Ok(PreparedClaim::Append {
            admission,
            record,
            response: claim_response(&checked),
        })
    }

    fn finish_claim(
        &self,
        admission: u64,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<(), OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::PendingClaim(pending) if pending.admission == admission)
        {
            return Err(OpError::Internal(
                "claim completion does not match the pending admission".into(),
            ));
        }
        let ResidentState::PendingClaim(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending claim while holding its lock");
        };
        let PendingClaim {
            operation,
            claim,
            ready,
            request_id,
            ..
        } = pending;
        let (lsn, result) = match outcome {
            Ok(lsn) => {
                let result = operation.commit_claim(ready.placement, lsn, &claim);
                (Some(lsn), result.map_err(|error| {
                    tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space claim needs replay reconciliation");
                    owner_faulted()
                }))
            }
            Err(error) => {
                tracing::error!(error = %error, "space claim WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                (None, Err(refusal))
            }
        };
        drop(operation);
        match result {
            Ok(receipt) => {
                self.watermark
                    .commit(receipt.lsn().raw(), receipt.lsn().raw());
                owner.state = ResidentState::Ready(ready);
                Ok(())
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id,
                    lsn,
                });
                Err(error)
            }
        }
    }

    /// Serve an ENTITY_CREATE or RELATION_CREATE as a request-origin derivation of the caller's
    /// generation. The WAL record is durable before the response; a repeated request id with the
    /// same inputs answers the recorded write, and with other inputs is a conflict.
    pub async fn write_graph(
        self: Arc<Self>,
        caller: RequestCaller,
        body: brain_protocol::envelope::request::RequestBody,
    ) -> Result<ResponseBody, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "GRAPH_WRITE")?;
        require_scope(&caller)?;
        let request = GraphRequest::prepare(body)?;
        let owner = self.clone();
        let prepared = glommio::executor()
            .spawn_blocking(move || owner.stage_graph(&caller, &request))
            .await?;
        let (staged, answer) = match prepared {
            PreparedGraph::Repeat(response) => return Ok(*response),
            PreparedGraph::Append { staged, answer } => (staged, answer),
        };
        let applied = self.append_derivation(staged).await?;
        answer.respond(&applied)
    }

    fn stage_graph(
        &self,
        caller: &RequestCaller,
        request: &GraphRequest,
    ) -> Result<PreparedGraph, OpError> {
        let mut owner = self.owner.try_lock().ok_or_else(owner_busy)?;
        let namespace = self.authenticated_namespace(&owner, caller)?;
        self.ready_for(&mut owner, namespace, caller.space_id)?;
        let ready = ready_state(&mut owner.state);
        let identity = ready.resident.identity();
        let operation = ready.resident.try_acquire(identity).map_err(use_refusal)?;
        let origin = DerivationOrigin::Request {
            request_id: request.request_id(),
            request_digest: request.digest(caller),
        };
        let receipt = operation.with_scoped_snapshot(unavailable, |txn, _| {
            read_space_derivation_receipt(txn, identity, origin).map_err(unavailable)
        })?;
        if let Some(receipt) = receipt {
            if receipt.origin() != origin {
                return Err(OpError::Conflict(
                    "graph write request_id was used with different inputs".into(),
                ));
            }
            let binding = ready.binding;
            return ready
                .custody
                .write(|keystore, ring| {
                    let root = GenerationRootKeys::new(identity, keystore, ring)?;
                    let keys = root.entity_keys(binding)?;
                    Ok(request
                        .repeat_answer(&operation, identity, namespace, origin, caller, &keys))
                })
                .map_err(custody_refusal)?
                .map(|response| PreparedGraph::Repeat(Box::new(response)));
        }
        let derivation = request.derivation(
            &operation,
            identity,
            namespace,
            origin,
            caller.mention_subject(),
            now_unix_nanos()?,
        )?;
        let staged = self.stage_derivation(&mut owner, operation, derivation, true)?;
        Ok(PreparedGraph::Append {
            staged,
            answer: request.answer(),
        })
    }

    /// The spaces with memories awaiting derivation, the resident space first.
    pub async fn derivation_targets(
        self: Arc<Self>,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationTarget>, SpaceDerivationPortError> {
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self.owner.try_lock().ok_or_else(port_owner_busy)?;
                owner_serves(&owner).map_err(port_error)?;
                let SpaceOwner {
                    state, derivation, ..
                } = &mut *owner;
                self.load_pending_spaces(derivation).map_err(port_error)?;
                let resident = match state {
                    ResidentState::Ready(ready) => Some(SpaceDerivationTarget::new(
                        ready.namespace,
                        ready.resident.identity().space(),
                    )),
                    _ => None,
                }
                .filter(|resident| derivation.spaces.contains(resident));
                let others = derivation
                    .spaces
                    .iter()
                    .copied()
                    .filter(|target| Some(*target) != resident);
                Ok(resident
                    .into_iter()
                    .chain(others)
                    .take(limit.get())
                    .collect())
            })
            .await
    }

    /// At most `limit` queued memories of the target's generation, with their
    /// plaintext. An empty answer means the queue is drained and the space's
    /// pending hint is cleared.
    pub async fn derivation_inputs(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> Result<Vec<SpaceDerivationInput>, SpaceDerivationPortError> {
        glommio::executor()
            .spawn_blocking(move || {
                let mut owner = self.owner.try_lock().ok_or_else(port_owner_busy)?;
                self.ready_for_derivation(&mut owner, target)?;
                let ready = ready_state(&mut owner.state);
                let identity = ready.resident.identity();
                let operation = ready
                    .resident
                    .try_acquire(identity)
                    .map_err(port_use_refusal)?;
                let queued = operation
                    .derivation_queue(limit.get())
                    .map_err(port_unavailable)?;
                if queued.is_empty() {
                    drop(operation);
                    self.clear_pending_space(&mut owner.derivation, target)
                        .map_err(port_error)?;
                    self.derivation_backlog.clear(target);
                    return Ok(Vec::new());
                }
                let namespace_name = self
                    .namespace_name(target.namespace())
                    .map_err(port_error)?;
                let binding = ready.binding;
                ready
                    .custody
                    .write(|keystore, ring| {
                        let root = GenerationRootKeys::new(identity, keystore, ring)?;
                        let keys = root.entity_keys(binding)?;
                        let mut inputs = Vec::with_capacity(queued.len());
                        for memory_id in queued {
                            let content = match operation.memory_content_get(memory_id, &keys) {
                                Ok(content) => content,
                                Err(error) => return Ok(Err(port_unavailable(error))),
                            };
                            // A queued memory that is no longer active carries no text;
                            // its commit settles the queue row as stale.
                            let input = match content {
                                Some((row, text, _)) => SpaceDerivationInput::new(
                                    memory_id,
                                    Arc::from(text.unwrap_or_default()),
                                    namespace_name.clone(),
                                    row.session(),
                                    row.kind().unwrap_or(MemoryKind::Episodic),
                                    row.subject(),
                                    row.created_at_unix_nanos,
                                    row.occurred_at_unix_nanos,
                                ),
                                None => SpaceDerivationInput::new(
                                    memory_id,
                                    Arc::from(""),
                                    namespace_name.clone(),
                                    SessionId::DEFAULT,
                                    MemoryKind::Episodic,
                                    None,
                                    0,
                                    None,
                                ),
                            };
                            inputs.push(input);
                        }
                        Ok(Ok(inputs))
                    })
                    .map_err(port_unavailable)?
            })
            .await
    }

    /// Commit one memory's derivation to the target's generation. The record is
    /// durable in the WAL before its rows; a memory no longer active settles
    /// only its queue row.
    pub async fn commit_derivation(
        self: Arc<Self>,
        target: SpaceDerivationTarget,
        memory_id: MemoryId,
        settlement: DerivationSettlement,
    ) -> Result<SpaceDerivationCommitted, SpaceDerivationPortError> {
        let owner = Arc::clone(&self);
        let staged = glommio::executor()
            .spawn_blocking(move || owner.stage_extraction(target, memory_id, settlement))
            .await?;
        let applied = self.append_derivation(staged).await.map_err(port_error)?;
        let counts = applied.outcome().receipt().counts();
        Ok(SpaceDerivationCommitted::new(
            counts,
            applied.into_documents(),
        ))
    }

    fn stage_extraction(
        &self,
        target: SpaceDerivationTarget,
        memory_id: MemoryId,
        settlement: DerivationSettlement,
    ) -> Result<StagedDerivation, SpaceDerivationPortError> {
        let mut owner = self.owner.try_lock().ok_or_else(port_owner_busy)?;
        self.ready_for_derivation(&mut owner, target)?;
        let ready = ready_state(&mut owner.state);
        let identity = ready.resident.identity();
        let operation = ready
            .resident
            .try_acquire(identity)
            .map_err(port_use_refusal)?;
        // A memory forgotten before its drain settles Stale under the
        // space payload key, which is admitted for it when absent.
        let (subject, session, settlement, admit_space_key) =
            match operation.memory_get(memory_id).map_err(port_unavailable)? {
                Some(row) => (row.subject(), row.session(), settlement, false),
                None => (
                    None,
                    SessionId::DEFAULT,
                    DerivationSettlement::Abandoned {
                        reason: "memory is no longer active".into(),
                    },
                    true,
                ),
            };
        let derivation = SpaceDerivation::new(
            identity,
            target.namespace(),
            DerivationOrigin::Extraction { memory_id },
            subject,
            session,
            now_unix_nanos().map_err(port_error)?,
            settlement,
        )
        .map_err(|invalid| SpaceDerivationPortError::Refused(invalid.to_string()))?;
        self.stage_derivation(&mut owner, operation, derivation, admit_space_key)
            .map_err(port_error)
    }

    /// Select the target's generation for a derivation step. A space that no
    /// longer exists loses its pending hint.
    fn ready_for_derivation(
        &self,
        owner: &mut SpaceOwner,
        target: SpaceDerivationTarget,
    ) -> Result<(), SpaceDerivationPortError> {
        owner_serves(owner).map_err(port_error)?;
        match self.ready_for(owner, target.namespace(), target.space()) {
            Ok(_) => Ok(()),
            Err(error @ OpError::NotFound { .. }) => {
                if let Err(clear) = self.clear_pending_space(&mut owner.derivation, target) {
                    tracing::debug!(error = %clear, "pending hint of a removed space was not cleared");
                    owner.derivation.spaces.remove(&target);
                }
                self.derivation_backlog.clear(target);
                tracing::debug!(error = %error, space = %target.space().0, "derivation target no longer exists");
                Err(SpaceDerivationPortError::SpaceGone)
            }
            Err(error) => Err(port_error(error)),
        }
    }

    /// Check the derivation against the ready generation, seal it, and stage
    /// it for its WAL append. The owner must hold its target `Ready`.
    fn stage_derivation(
        &self,
        owner: &mut SpaceOwner,
        operation: ResidentSpaceUse,
        derivation: SpaceDerivation,
        admit_subject: bool,
    ) -> Result<StagedDerivation, OpError> {
        let admission = owner
            .last_admission
            .checked_add(1)
            .ok_or_else(|| OpError::PermanentFault("space admission sequence exhausted".into()))?;
        let ready = ready_state(&mut owner.state);
        let identity = ready.resident.identity();
        let binding = ready.binding;
        if admit_subject {
            let admitted = ready.custody.write(|keystore, ring| {
                GenerationRootKeys::new(identity, keystore, ring)?
                    .admit_payload_key(binding, derivation.subject())
            });
            match admitted {
                Ok(_) => {}
                Err(CustodyError::Uncertain(error)) => {
                    drop(operation);
                    let ready = take_ready(&mut owner.state);
                    owner.state = ResidentState::Faulted(FaultedSpace {
                        ready,
                        request_id: derivation_request_id(derivation.origin()),
                        lsn: None,
                    });
                    tracing::error!(error = %error, "space payload custody publication needs reconciliation");
                    return Err(owner_faulted());
                }
                Err(error) => return Err(custody_refusal(error)),
            }
        }
        let sealed = ready
            .custody
            .write(|keystore, ring| {
                let root = GenerationRootKeys::new(identity, keystore, ring)?;
                let keys = root.entity_keys(binding)?;
                Ok(operation
                    .check_derivation(&derivation, &keys)
                    .map_err(derivation_error)
                    .and_then(|_| {
                        derivation
                            .seal_body(&keys)
                            .map_err(|error| derivation_error(error.into()))
                    }))
            })
            .map_err(custody_refusal)??;
        let payload = SpaceDerivationPayload::new(
            identity,
            derivation.namespace(),
            wal_origin(derivation.origin()),
            derivation.subject().map(SubjectId::to_bytes),
            derivation.derived_at_unix_nanos(),
            sealed,
        )
        .map_err(unavailable)?;
        let record = payload.wal_record();
        let ready = take_ready(&mut owner.state);
        owner.last_admission = admission;
        owner.state = ResidentState::PendingDerivation(PendingDerivation {
            operation,
            derivation,
            ready,
            admission,
        });
        Ok(StagedDerivation { admission, record })
    }

    /// Sync a staged derivation's WAL record, then apply it to its generation.
    async fn append_derivation(
        self: &Arc<Self>,
        staged: StagedDerivation,
    ) -> Result<SpaceDerivationApplied, OpError> {
        let StagedDerivation { admission, record } = staged;
        let outcome = self.wal.append(record).await;
        #[cfg(feature = "wal-crash-test-hooks")]
        if let (Some(marker), Ok(lsn)) = (&self.wal_sync_marker, &outcome) {
            std::fs::write(marker, lsn.raw().to_string())
                .expect("write post-sync derivation crash-test marker");
            loop {
                glommio::timer::sleep(std::time::Duration::from_secs(60)).await;
            }
        }
        let owner = Arc::clone(self);
        glommio::executor()
            .spawn_blocking(move || owner.finish_derivation(admission, outcome))
            .await
    }

    fn finish_derivation(
        &self,
        admission: u64,
        outcome: Result<Lsn, WalSinkError>,
    ) -> Result<SpaceDerivationApplied, OpError> {
        let mut owner = self.owner.lock();
        if !matches!(&owner.state, ResidentState::PendingDerivation(pending) if pending.admission == admission)
        {
            return Err(OpError::Internal(
                "derivation completion does not match the pending admission".into(),
            ));
        }
        let ResidentState::PendingDerivation(pending) =
            std::mem::replace(&mut owner.state, ResidentState::Empty)
        else {
            unreachable!("verified pending derivation while holding its lock");
        };
        let PendingDerivation {
            operation,
            derivation,
            ready,
            ..
        } = pending;
        let request_id = derivation_request_id(derivation.origin());
        let (lsn, result) = match outcome {
            Ok(lsn) => {
                let identity = ready.resident.identity();
                let binding = ready.binding;
                let placement = ready.placement;
                let result = ready
                    .custody
                    .write(|keystore, ring| {
                        let root = GenerationRootKeys::new(identity, keystore, ring)?;
                        let keys = root.entity_keys(binding)?;
                        Ok(operation.commit_derivation(placement, lsn, &derivation, &keys))
                    })
                    .map_err(|error| error.to_string())
                    .and_then(|committed| committed.map_err(|error| error.to_string()));
                (Some(lsn), result.map_err(|error| {
                    tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space derivation needs replay reconciliation");
                    owner_faulted()
                }))
            }
            Err(error) => {
                tracing::error!(error = %error, "space derivation WAL disposition is unresolved");
                let refusal = match error {
                    WalSinkError::StorageFaulted { detail } => {
                        OpError::ShardStorageFaulted { detail }
                    }
                    _ => owner_faulted(),
                };
                (None, Err(refusal))
            }
        };
        if result.is_ok() {
            self.derivation_backlog.measure(ready.namespace, &operation);
        }
        drop(operation);
        match result {
            Ok(applied) => {
                let lsn = applied.outcome().receipt().lsn();
                self.watermark.commit(lsn.raw(), lsn.raw());
                owner.state = ResidentState::Ready(ready);
                Ok(applied)
            }
            Err(error) => {
                owner.state = ResidentState::Faulted(FaultedSpace {
                    ready,
                    request_id,
                    lsn,
                });
                Err(error)
            }
        }
    }

    /// Record durably that `space` holds memories awaiting derivation, before
    /// the write that queues them reaches the WAL. A failed mark refuses that
    /// write, so no queued memory is left without a hint.
    pub fn mark_derivation_pending(
        &self,
        pending: &mut PendingSpaces,
        namespace: NamespaceId,
        space: SpaceId,
    ) -> Result<(), OpError> {
        let target = SpaceDerivationTarget::new(namespace, space);
        if pending.spaces.contains(&target) {
            return Ok(());
        }
        let control = self.stores.get(namespace).map_err(unavailable)?;
        let txn = control.write_txn().map_err(unavailable)?;
        derivation_pending_mark(&txn, space, now_unix_nanos()?).map_err(unavailable)?;
        txn.commit().map_err(unavailable)?;
        if pending.spaces.len() < MAX_PENDING_SPACES {
            pending.spaces.insert(target);
        } else {
            pending.truncated = true;
        }
        Ok(())
    }

    /// Remove a drained or removed space's hint. Once a truncated set empties,
    /// the next target listing reloads the hints it could not hold.
    fn clear_pending_space(
        &self,
        pending: &mut PendingSpaces,
        target: SpaceDerivationTarget,
    ) -> Result<(), OpError> {
        let control = self.stores.get(target.namespace()).map_err(unavailable)?;
        let txn = control.write_txn().map_err(unavailable)?;
        derivation_pending_clear(&txn, target.space()).map_err(unavailable)?;
        txn.commit().map_err(unavailable)?;
        pending.spaces.remove(&target);
        if pending.truncated && pending.spaces.is_empty() {
            pending.loaded = false;
            pending.truncated = false;
        }
        Ok(())
    }

    /// Read the hint tables of every namespace with a control store, once.
    fn load_pending_spaces(&self, pending: &mut PendingSpaces) -> Result<(), OpError> {
        if pending.loaded {
            return Ok(());
        }
        let catalog = self.stores.catalog();
        for namespace in catalog.snapshot().keys().copied() {
            if namespace.is_system() {
                continue;
            }
            let Some(paths) = catalog.lookup(namespace) else {
                continue;
            };
            if !paths.metadata_db().is_file() {
                continue;
            }
            let remaining = MAX_PENDING_SPACES - pending.spaces.len();
            if remaining == 0 {
                pending.truncated = true;
                break;
            }
            let control = self.stores.get(namespace).map_err(unavailable)?;
            let txn = control.read_txn().map_err(unavailable)?;
            let marked = derivation_pending_list(&txn, remaining).map_err(unavailable)?;
            if marked.len() == remaining {
                pending.truncated = true;
            }
            pending.spaces.extend(
                marked
                    .into_iter()
                    .map(|(space, _)| SpaceDerivationTarget::new(namespace, space)),
            );
        }
        pending.loaded = true;
        Ok(())
    }
}

fn claim_response(receipt: &brain_metadata::SpaceClaimReceipt) -> StatementCreateResponse {
    let id = receipt.stored_statement_id().to_bytes();
    let (auto_superseded, chain_root) = match receipt.ending() {
        brain_metadata::statement::CellEnding::Won {
            superseded,
            chain_root,
        } => (
            superseded.first().map_or([0; 16], |s| s.to_bytes()),
            chain_root.to_bytes(),
        ),
        _ => ([0; 16], id),
    };
    StatementCreateResponse {
        statement_id: id,
        auto_superseded,
        chain_root,
    }
}

/// Builds the WAL payload and the generation claim from one request; validity `0` is absent.
fn claim_from_request(
    request: &StatementCreateRequest,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    digest: [u8; 32],
    statement_id: StatementId,
    created_at_unix_nanos: u64,
    writer: ClaimWriter,
) -> Result<(SpaceClaimPayload, GenerationClaim), OpError> {
    let invalid = |field: &str, detail: &dyn std::fmt::Display| {
        OpError::InvalidRequest(format!("STATEMENT_CREATE {field}: {detail}"))
    };
    let kind = brain_protocol::statement_kind_from_wire(request.kind);
    if kind == StatementKind::Event {
        return Err(invalid("kind", &"Event claims are not supported"));
    }
    if request.event_at_unix_nanos != 0 {
        return Err(invalid(
            "event_at_unix_nanos",
            &"only Event kind may set event_at_unix_nanos",
        ));
    }
    let EvidenceRefWire::Inline(ids) = &request.evidence;
    let evidence: Vec<MemoryId> = ids.iter().map(|id| MemoryId::from_be_bytes(*id)).collect();
    let optional = |value: u64| (value != 0).then_some(value);
    let wal_claim = WalClaim::new(
        statement_id,
        kind,
        request.subject,
        request.predicate.clone(),
        brain_protocol::statement_object_from_wire(&request.object),
        request.confidence,
        request.extractor_id,
        request.schema_version,
        request.session_id,
        optional(request.valid_from_unix_nanos),
        optional(request.valid_to_unix_nanos),
        None,
        evidence,
        writer,
    )
    .map_err(|error| match error {
        SpaceClaimPayloadError::EvidenceCount(_) | SpaceClaimPayloadError::DuplicateEvidence => {
            invalid_field("evidence", &format_args!("STATEMENT_CREATE claim: {error}"))
        }
        SpaceClaimPayloadError::InvalidValidity => invalid_field(
            "valid_to_unix_nanos",
            &format_args!("STATEMENT_CREATE claim: {error}"),
        ),
        error => invalid("claim", &error),
    })?;
    let payload = SpaceClaimPayload::new(
        identity,
        RequestId::from(request.request_id),
        digest,
        created_at_unix_nanos,
        wal_claim,
    )
    .map_err(|error| invalid("claim", &error))?;
    let claim = GenerationClaim::from_wal(identity, namespace, &payload)
        .map_err(|error| claim_error(error.into()))?;
    Ok((payload, claim))
}

/// Digest of the request content and the authenticated writer that a repeated request id must
/// reproduce, so a request id reused by another credential is a conflict; the minted statement
/// id is not part of it.
fn claim_request_digest(request: &StatementCreateRequest, writer: &ClaimWriter) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"space_claim:");
    hasher.update(&[writer.tier() as u8]);
    hasher.update(&writer.key_id().to_le_bytes());
    hasher.update(&writer.source_group_id().to_le_bytes());
    for subject in [writer.acts_as(), writer.asserted_by()] {
        match subject {
            Some(subject) => {
                hasher.update(&[1]);
                hasher.update(&subject);
            }
            None => {
                hasher.update(&[0]);
            }
        }
    }
    hasher.update(&[request.kind.as_storage_byte()]);
    hasher.update(&request.subject);
    hasher.update(&(request.predicate.len() as u32).to_le_bytes());
    hasher.update(request.predicate.as_bytes());
    hasher.update(&[request.object.discriminant()]);
    match &request.object {
        StatementObjectWire::EntityRef(id) | StatementObjectWire::StatementRef(id) => {
            hasher.update(id);
        }
        StatementObjectWire::MemoryRef(id) => {
            hasher.update(id);
        }
        StatementObjectWire::Value(value) => match value {
            StatementValueWire::Text(text) => {
                hasher.update(b"T");
                hasher.update(&(text.len() as u32).to_le_bytes());
                hasher.update(text.as_bytes());
            }
            StatementValueWire::Integer(value) => {
                hasher.update(b"I");
                hasher.update(&value.to_le_bytes());
            }
            StatementValueWire::Float(value) => {
                hasher.update(b"F");
                hasher.update(&value.to_le_bytes());
            }
            StatementValueWire::Bool(value) => {
                hasher.update(b"B");
                hasher.update(&[u8::from(*value)]);
            }
            StatementValueWire::UnixNanos(value) => {
                hasher.update(b"N");
                hasher.update(&value.to_le_bytes());
            }
            StatementValueWire::Blob(bytes) => {
                hasher.update(b"L");
                hasher.update(&(bytes.len() as u32).to_le_bytes());
                hasher.update(bytes);
            }
        },
    }
    hasher.update(&request.confidence.to_le_bytes());
    hasher.update(&request.extractor_id.to_le_bytes());
    hasher.update(&request.valid_from_unix_nanos.to_le_bytes());
    hasher.update(&request.valid_to_unix_nanos.to_le_bytes());
    hasher.update(&request.event_at_unix_nanos.to_le_bytes());
    hasher.update(&request.schema_version.to_le_bytes());
    hasher.update(&request.session_id.to_le_bytes());
    let EvidenceRefWire::Inline(ids) = &request.evidence;
    hasher.update(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        hasher.update(id);
    }
    *hasher.finalize().as_bytes()
}

/// A validated ENTITY_CREATE or RELATION_CREATE.
enum GraphRequest {
    Entity(brain_protocol::EntityCreateRequest),
    Relation {
        request: brain_protocol::RelationCreateRequest,
        evidence: Vec<MemoryId>,
    },
}

impl GraphRequest {
    /// Refuses a request whose shape no generation accepts: an invalid field,
    /// relation properties, or a missing request id.
    fn prepare(body: brain_protocol::envelope::request::RequestBody) -> Result<Self, OpError> {
        use brain_protocol::envelope::request::RequestBody;
        let request = match body {
            RequestBody::EntityCreate(request) => {
                brain_ops::handlers::entity::validate_entity_create_request(&request)?;
                Self::Entity(request)
            }
            RequestBody::RelationCreate(request) => {
                brain_ops::handlers::relation::validate_relation_create_request(&request)?;
                if !request.properties_blob.is_empty() {
                    return Err(OpError::InvalidRequest(
                        "RELATION_CREATE properties are not supported on an exact space".into(),
                    ));
                }
                let evidence = brain_protocol::evidence_memory_ids_from_wire(&request.evidence)
                    .map_err(|error| {
                        OpError::InvalidRequest(format!("evidence decode: {error}"))
                    })?;
                Self::Relation { request, evidence }
            }
            _ => {
                return Err(OpError::InvalidRequest(
                    "a graph write is an ENTITY_CREATE or a RELATION_CREATE".into(),
                ))
            }
        };
        if request.request_id().0.is_nil() {
            return Err(OpError::InvalidRequest(
                "a graph write requires a nonzero request_id".into(),
            ));
        }
        Ok(request)
    }

    fn request_id(&self) -> RequestId {
        RequestId::from(match self {
            Self::Entity(request) => request.request_id,
            Self::Relation { request, .. } => request.request_id,
        })
    }

    fn answer(&self) -> GraphAnswer {
        match self {
            Self::Entity(_) => GraphAnswer::Entity,
            Self::Relation { .. } => GraphAnswer::Relation,
        }
    }

    /// Digest of the request content and the effective writer that a repeated
    /// request id must reproduce; minted ids are not part of it.
    fn digest(&self, caller: &RequestCaller) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        let put = |hasher: &mut blake3::Hasher, bytes: &[u8]| {
            hasher.update(&(bytes.len() as u32).to_le_bytes());
            hasher.update(bytes);
        };
        hasher.update(b"space_graph:");
        hasher.update(&[caller.trust_tier() as u8]);
        match caller.mention_subject() {
            Some(subject) => {
                hasher.update(&[1]);
                hasher.update(&subject.to_bytes());
            }
            None => {
                hasher.update(&[0]);
            }
        }
        match self {
            Self::Entity(request) => {
                hasher.update(b"E");
                hasher.update(&request.entity_type_id.to_le_bytes());
                put(&mut hasher, request.canonical_name.as_bytes());
                put(&mut hasher, &request.attributes_blob);
                hasher.update(&request.session_id.to_le_bytes());
            }
            Self::Relation { request, evidence } => {
                hasher.update(b"R");
                put(&mut hasher, request.relation_type.as_bytes());
                hasher.update(&request.from_entity);
                hasher.update(&request.to_entity);
                hasher.update(&(evidence.len() as u32).to_le_bytes());
                for id in evidence {
                    hasher.update(&id.to_be_bytes());
                }
                hasher.update(&request.extractor_id.to_le_bytes());
                hasher.update(&request.confidence.to_le_bytes());
                hasher.update(&request.valid_from_unix_nanos.to_le_bytes());
                hasher.update(&request.valid_to_unix_nanos.to_le_bytes());
                hasher.update(&request.session_id.to_le_bytes());
            }
        }
        *hasher.finalize().as_bytes()
    }

    /// The request-origin record of this write, with the ids it mints.
    fn derivation(
        &self,
        operation: &ResidentSpaceUse,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        subject: Option<SubjectId>,
        at_unix_nanos: u64,
    ) -> Result<SpaceDerivation, OpError> {
        let request_id = self.request_id();
        let (graph, session) = match self {
            Self::Entity(request) => {
                let entity_type = entity_type_qname(operation, request.entity_type_id)?;
                let entity = DerivedEntity::new(
                    EntityId::from_bytes(minted_id(b"space-graph-entity", identity, request_id)),
                    entity_type,
                    request.canonical_name.clone(),
                    request.attributes_blob.clone(),
                    1.0,
                )
                .map_err(invalid_graph)?;
                (
                    DerivedGraph::new(vec![entity], Vec::new(), Vec::new()),
                    request.session_id,
                )
            }
            Self::Relation { request, .. } => (
                DerivedGraph::new(
                    Vec::new(),
                    Vec::new(),
                    vec![self.relation(RelationId::from_bytes(minted_id(
                        b"space-graph-relation",
                        identity,
                        request_id,
                    )))?],
                ),
                request.session_id,
            ),
        };
        SpaceDerivation::new(
            identity,
            namespace,
            origin,
            subject,
            SessionId::from(session),
            at_unix_nanos,
            DerivationSettlement::Graph(graph.map_err(invalid_graph)?),
        )
        .map_err(invalid_graph)
    }

    fn relation(&self, id: RelationId) -> Result<DerivedRelation, OpError> {
        let Self::Relation { request, evidence } = self else {
            return Err(OpError::Internal("not a RELATION_CREATE".into()));
        };
        let optional = |value: u64| (value != 0).then_some(value);
        DerivedRelation::new(
            id,
            QualifiedName::parse(&request.relation_type).map_err(invalid_graph)?,
            DerivedNode::Existing(EntityId::from(request.from_entity)),
            DerivedNode::Existing(EntityId::from(request.to_entity)),
            request.confidence,
            ExtractorId::from(request.extractor_id),
            evidence.clone(),
            optional(request.valid_from_unix_nanos),
            optional(request.valid_to_unix_nanos),
        )
        .map_err(invalid_graph)
    }

    /// The id a recorded request answers: the entity its name resolves to, or
    /// the relation it created or folded into.
    fn repeat_answer(
        &self,
        operation: &ResidentSpaceUse,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        origin: DerivationOrigin,
        caller: &RequestCaller,
        keys: &dyn brain_metadata::tables::entity_mention::EntityKeys,
    ) -> Result<ResponseBody, OpError> {
        let request_id = self.request_id();
        match self {
            Self::Entity(request) => {
                let minted =
                    EntityId::from_bytes(minted_id(b"space-graph-entity", identity, request_id));
                let resolved = operation.with_scoped_snapshot(unavailable, |txn, scope| {
                    brain_metadata::entity::ops::entity_lookup_by_name_tag(
                        txn,
                        keys,
                        scope,
                        EntityTypeId(request.entity_type_id),
                        &request.canonical_name,
                    )
                    .map_err(unavailable)
                })?;
                Ok(ResponseBody::EntityCreate(
                    brain_protocol::EntityCreateResponse {
                        entity_id: resolved.unwrap_or(minted).to_bytes(),
                    },
                ))
            }
            Self::Relation { .. } => {
                let minted = RelationId::from_bytes(minted_id(
                    b"space-graph-relation",
                    identity,
                    request_id,
                ));
                let stored = operation.with_scoped_snapshot(unavailable, |txn, _| {
                    let table = txn
                        .open_table(brain_metadata::tables::relation::RELATION_METADATA_TABLE)
                        .map_err(unavailable)?;
                    let present = redb::ReadableTable::get(&table, &minted.to_bytes())
                        .map_err(unavailable)?
                        .is_some();
                    Ok(present)
                })?;
                let relation_id = if stored {
                    minted
                } else {
                    // The recorded relation folded into an identical one; the
                    // same content applied again resolves to it.
                    let probe = SpaceDerivation::new(
                        identity,
                        namespace,
                        DerivationOrigin::Request {
                            request_id: RequestId::new(),
                            request_digest: match origin {
                                DerivationOrigin::Request { request_digest, .. } => request_digest,
                                DerivationOrigin::Extraction { .. } => [1; 32],
                            },
                        },
                        caller.mention_subject(),
                        SessionId::DEFAULT,
                        now_unix_nanos()?,
                        DerivationSettlement::Graph(
                            DerivedGraph::new(
                                Vec::new(),
                                Vec::new(),
                                vec![self.relation(RelationId::new())?],
                            )
                            .map_err(invalid_graph)?,
                        ),
                    )
                    .map_err(invalid_graph)?;
                    let applied = operation
                        .check_derivation(&probe, keys)
                        .map_err(derivation_error)?;
                    *applied.relations().first().ok_or_else(|| {
                        OpError::Internal("recorded relation resolves to no relation".into())
                    })?
                };
                Ok(ResponseBody::RelationCreate(
                    brain_protocol::RelationCreateResponse {
                        relation_id: relation_id.to_bytes(),
                    },
                ))
            }
        }
    }
}

impl GraphAnswer {
    fn respond(self, applied: &SpaceDerivationApplied) -> Result<ResponseBody, OpError> {
        let missing = || OpError::Internal("committed graph write recorded no id".into());
        Ok(match self {
            Self::Entity => ResponseBody::EntityCreate(brain_protocol::EntityCreateResponse {
                entity_id: applied.entities().first().ok_or_else(missing)?.to_bytes(),
            }),
            Self::Relation => {
                ResponseBody::RelationCreate(brain_protocol::RelationCreateResponse {
                    relation_id: applied.relations().first().ok_or_else(missing)?.to_bytes(),
                })
            }
        })
    }
}

/// The qualified name of an entity type id declared in, or inherited by, the
/// generation's space.
fn entity_type_qname(
    operation: &ResidentSpaceUse,
    entity_type_id: u32,
) -> Result<QualifiedName, OpError> {
    let name = operation.with_scoped_snapshot(unavailable, |txn, scope| {
        let types = brain_metadata::entity::types::entity_type_list_scoped(
            txn,
            brain_metadata::TypeScope::space(scope.namespace_id, scope.space_id_bytes),
        )
        .map_err(unavailable)?;
        Ok(types
            .into_iter()
            .find(|row| row.entity_type_id == entity_type_id)
            .map(|row| row.name))
    })?;
    let name = name.ok_or_else(|| {
        OpError::InvalidRequest(format!("unknown entity_type_id {entity_type_id}"))
    })?;
    QualifiedName::parse(&name)
        .or_else(|_| QualifiedName::parse(&format!("brain:{name}")))
        .map_err(invalid_graph)
}

/// An id minted from the generation and the request id, so every retry of
/// one request names the same rows.
fn minted_id(domain: &[u8], identity: SpaceIdentity, request_id: RequestId) -> [u8; 16] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(domain);
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    hasher.update(&<[u8; 16]>::from(request_id));
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    // RFC 9562 version 8 and variant bits.
    id[6] = (id[6] & 0x0f) | 0x80;
    id[8] = (id[8] & 0x3f) | 0x80;
    id
}

fn wal_origin(origin: DerivationOrigin) -> SpaceDerivationOrigin {
    match origin {
        DerivationOrigin::Extraction { memory_id } => {
            SpaceDerivationOrigin::Extraction { memory_id }
        }
        DerivationOrigin::Request {
            request_id,
            request_digest,
        } => SpaceDerivationOrigin::Request {
            request_id,
            request_hash: request_digest,
        },
    }
}

/// The request a faulted derivation is reported under: the request id, or the
/// extraction memory's id bytes.
fn derivation_request_id(origin: DerivationOrigin) -> RequestId {
    match origin {
        DerivationOrigin::Extraction { memory_id } => {
            RequestId(uuid::Uuid::from_bytes(memory_id.to_be_bytes()))
        }
        DerivationOrigin::Request { request_id, .. } => request_id,
    }
}
