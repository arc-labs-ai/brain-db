//! Claim, entity and relation corrections as one edit of the caller's exact
//! generation: STATEMENT_SUPERSEDE, TOMBSTONE, RETRACT, VOID,
//! RESOLVE_CONFLICT and RETIER; ENTITY_UPDATE, RENAME, MERGE, UNMERGE and
//! TOMBSTONE; RELATION_SUPERSEDE and TOMBSTONE.
//!
//! The space's lane answers a request id already on record from its receipt:
//! the same content answers what the first request answered, stamped with
//! its instant, other content is a conflict, and neither appends anything.
//! Otherwise the lane runs the edit's gate on the generation's committed
//! rows, admits the payload key spellings are sealed under, and checks the
//! edit in a transaction it rolls back. An edit the generation refuses, or
//! whose answer is a refusal, appends nothing. The lane then appends one
//! `SpaceEdit` record, its spellings sealed, commits the edit at that
//! record's LSN and answers from that commit. An entity update or rename
//! answers the entity as the generation then reads it. An applied edit
//! publishes its subscribe event on its space's subscriptions; a repeat
//! publishes nothing.

mod events;
mod record;

use std::sync::Arc;

use brain_metadata::space_edit::{
    read_space_edit_receipt, SpaceEdit, SpaceEditAnswer, SpaceEditOp, SpaceEditOutcome,
};
use brain_ops::handlers::entity::entity_get_in;
use brain_ops::index::text_indexer::LexicalChange;
use brain_ops::writer::WalSinkError;
use brain_ops::{edit_refusal, EditTarget, EditView, NativeSpaceEdit, OpError, RequestCaller};
use brain_planner::executor::ResidentSpaceRecordsError;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::EntityGetRequest;
use brain_storage::wal::Lsn;

use events::EditEvents;
pub use record::{
    edit_of_record, edit_record, edit_record_header, EditRecordError, EditRecordHeader,
};

use super::derivation::{admit_payload_key, statement_lexical_effect};
use super::errors::{unavailable, use_refusal};
use super::registry::JobClass;
use super::writes::{apply_failed, unresolved, Effect, LaneCtx, Stage, StageError};
use super::{now_unix_nanos, require_scope, SpaceOperations};

/// A claim, entity or relation correction by its effective caller.
pub struct EditWrite {
    edit: NativeSpaceEdit,
    events: EditEvents,
}

/// An edit staged on its space's lane, waiting for its WAL append.
pub struct PendingEdit {
    request: NativeSpaceEdit,
    edit: SpaceEdit,
    events: EditEvents,
}

impl SpaceOperations {
    /// Serve a correction in the caller's exact generation. The WAL
    /// record is durable before the answer, and a failed commit faults the
    /// space until replay reconciles it. The caller is the effective
    /// identity, the `act_as` target when the request names one.
    pub async fn edit(
        self: Arc<Self>,
        caller: RequestCaller,
        body: RequestBody,
    ) -> Result<ResponseBody, OpError> {
        let events = EditEvents::new(Arc::clone(&self.events), caller.space_id, &body);
        let edit = NativeSpaceEdit::prepare(&caller, body)?;
        require_scope(&caller)?;
        let key = self.slot_key(&caller).await?;
        self.submit(key, EditWrite { edit, events }, JobClass::Foreground, None)
            .await
    }
}

impl EditWrite {
    /// Answer a recorded request, or gate and check the edit against the
    /// generation and yield its record.
    pub fn stage(self, ctx: &mut LaneCtx<'_>) -> Stage<ResponseBody, PendingEdit> {
        self.try_stage(ctx).into()
    }

    fn try_stage(self, ctx: &LaneCtx<'_>) -> Result<Stage<ResponseBody, PendingEdit>, StageError> {
        let Self {
            edit: request,
            mut events,
        } = self;
        let records = ctx.records();
        let target = EditTarget {
            identity: ctx.identity(),
            namespace: ctx.namespace(),
            at_unix_nanos: now_unix_nanos()?,
        };
        let recorded = records.with_scoped_snapshot(unavailable, |txn, scope| {
            let receipt = read_space_edit_receipt(
                txn,
                target.identity,
                target.namespace,
                request.request_id(),
            )
            .map_err(edit_refusal)?;
            let view = EditView {
                snapshot: txn,
                scope,
                keys: ctx.keys(),
            };
            Ok(receipt.map(|receipt| request.recorded_response(&receipt, &view)))
        })?;
        if let Some(answer) = recorded {
            return Ok(Stage::Answer(answer));
        }
        let edit =
            records.with_scoped_snapshot(unavailable, |txn, _| request.stage(txn, target))?;
        let sealed = matches!(
            edit.op(),
            SpaceEditOp::EntityUpdate { .. } | SpaceEditOp::EntityRename { .. }
        );
        admit_payload_key(
            ctx,
            sealed.then_some(edit.origin().subject),
            request.request_id(),
        )?;
        let checked = records.check_edit(&edit, ctx.keys()).map_err(edit_error)?;
        request.check_answer(&checked)?;
        if let SpaceEditOp::EntityRename { id, .. } = edit.op() {
            let request = EntityGetRequest {
                entity_id: id.to_bytes(),
                act_as: None,
            };
            let before = records.with_scoped_snapshot(unavailable, |txn, scope| {
                entity_get_in(txn, scope, ctx.keys(), request)
            })?;
            events.name_before(before.entity.canonical_name);
        }
        let payload = edit_record(&edit, ctx.keys())
            .map_err(|error| OpError::PermanentFault(format!("space edit record: {error}")))?;
        Ok(Stage::Append {
            record: payload.wal_record(),
            pending: PendingEdit {
                request,
                edit,
                events,
            },
        })
    }
}

impl PendingEdit {
    /// Commit the edit at its synced LSN and answer from that commit. An
    /// unresolved append or a failed commit faults the space; a storage fault
    /// is answered as the shard's.
    pub fn finish(
        self,
        ctx: &LaneCtx<'_>,
        outcome: Result<Lsn, WalSinkError>,
    ) -> (Effect, Result<ResponseBody, OpError>) {
        let Self {
            request,
            edit,
            events,
        } = self;
        let request_id = edit.origin().request_id;
        let lsn = match outcome {
            Ok(lsn) => lsn,
            Err(error) => return unresolved("space edit", request_id, error),
        };
        match ctx
            .records()
            .commit_edit(ctx.placement(), lsn, &edit, ctx.keys())
        {
            Ok(committed) => {
                let (committed, fact_sources) = committed.into_parts();
                let answer = ctx
                    .records()
                    .with_scoped_snapshot(unavailable, |txn, scope| {
                        let view = EditView {
                            snapshot: txn,
                            scope,
                            keys: ctx.keys(),
                        };
                        request.response(&edit, &committed, &view)
                    });
                if let (SpaceEditOutcome::Applied(applied), Ok(response)) = (&committed, &answer) {
                    events.publish(applied, response, committed.at_unix_nanos(&edit));
                }
                let mut lexical = match committed {
                    SpaceEditOutcome::Applied(SpaceEditAnswer::Superseded { new, .. }) => {
                        statement_lexical_effect(ctx, new)
                    }
                    _ => Vec::new(),
                };
                if !fact_sources.is_empty() {
                    lexical.push(LexicalChange::FactSourcesChanged {
                        space: brain_index::SpaceAddress::new(
                            ctx.namespace(),
                            ctx.identity().space(),
                        ),
                        sources: fact_sources,
                    });
                }
                (Effect::Applied { lsn, lexical }, answer)
            }
            Err(error) => {
                tracing::error!(wal_lsn = lsn.raw(), error = %error, "synced space edit needs replay reconciliation");
                apply_failed(request_id, lsn)
            }
        }
    }
}

/// An edit the generation refused answers as the edit's refusal; any other
/// failure is the resident generation's.
fn edit_error(error: ResidentSpaceRecordsError) -> OpError {
    match error {
        ResidentSpaceRecordsError::Edit(error) => edit_refusal(error),
        other => use_refusal(other),
    }
}
