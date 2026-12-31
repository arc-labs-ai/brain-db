//! Recovery apply paths for opaque-body WAL payloads carried in the
//! [`WalPayload::PhaseBody`](brain_storage::wal::payload::WalPayload::PhaseBody)
//! envelope.
//!
//! Each method decodes the body (selected by the record's
//! [`WalRecordKind`](brain_storage::wal::kinds::WalRecordKind)), then calls
//! the same brain-metadata helper the live writer used, so replay and the
//! original write converge on identical redb state. Each opens its own
//! write transaction and advances `next_lsn`, matching the relation
//! recovery paths.
//!
//! Replay is idempotent. Recovery re-runs every record above the
//! checkpoint `durable_lsn`; a crash mid-replay (before the next
//! checkpoint) re-applies the same records on restart. Where a helper
//! is not naturally re-runnable, the apply method guards on current
//! state (see `apply_entity_create`).

use crate::StatementWriteTransaction;
use brain_core::{EntityId, StatementId, TombstoneReason};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::{payload::PhaseBodyRecord, Lsn};
use redb::{ReadableTable, WriteTransaction};

use crate::db::MetadataDb;
use crate::entity::merge::{merge_entity, unmerge_entity, EntityMergeOpError, MergeActor};
use crate::entity::ops::{
    entity_identity_get_inside_wtxn, entity_mention_record, entity_put, entity_rename,
    entity_tombstone, EntityOpError,
};
use crate::extractor::ops::extractor_drop_declared;
use crate::recovery::currency::{retier_statement, void_statement, RetierOutcome, VoidOutcome};
use crate::recovery::phase_bodies::{
    decode_entity_create, decode_entity_merge, decode_entity_rename, decode_entity_tombstone,
    decode_entity_unmerge, decode_entity_update, decode_schema_update, decode_space_create,
    decode_space_delete, decode_statement_create, decode_statement_resolve_conflict,
    decode_statement_retier, decode_statement_supersede, decode_statement_tombstone,
    decode_statement_void, SchemaUpdateBody,
};
use crate::relation::types::{relation_type_drop_one, relation_type_drop_schema_declared};
use crate::schema::apply::resolve_redeclarations;
use crate::schema::predicate::{
    predicate_drop_one, predicate_drop_schema_declared, predicate_intern_or_get,
};
use crate::schema::store::{
    declared_context_wtxn, schema_get, schema_upload_with_mode, SourceMode,
};
use crate::statement::resolve::{contest_resolve, tier_from_byte};
use crate::statement::{
    evidence_overflow_put, statement_create, statement_supersede, statement_tombstone,
    StatementOpError,
};
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use crate::tables::contradiction::{
    contest_index_key, contradiction_outcome, ContradictionAudit,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use crate::tables::entity::{EntityMetadata, ENTITIES_TABLE};
use crate::tables::entity_mention::AttributeIntent;
use crate::tables::scope::{DeclScope, RowScope};
use crate::tables::statement::{
    statement_flags, statement_from_metadata, OpenStatementRows, StatementMetadata,
};
use brain_protocol::schema::{parse_schema, validate_with};
use brain_protocol::schema_drop_target::{PREDICATE, RELATION_TYPE};

use super::{
    names_another_tenants_row, registry_rejection_is_replayable, schema_rejection_is_replayable,
    transient, SchemaReplayDisposition, SchemaReplayError,
};

fn replay_schema_update(
    wtxn: &WriteTransaction,
    b: &SchemaUpdateBody,
) -> Result<(), SchemaReplayError> {
    // UPLOAD and REPLACE carry DSL source. DROP carries the narrowed AST as JSON.
    for target in &b.drops {
        if !matches!(target.kind, PREDICATE | RELATION_TYPE) {
            return Err(SchemaReplayError::UnknownDropKind(target.kind));
        }
    }
    let parsed = if b.drops.is_empty() {
        parse_schema(std::str::from_utf8(&b.blob)?)?
    } else {
        serde_json::from_slice(&b.blob)?
    };
    let scope = DeclScope::space(&b.namespace, b.space);
    let (mode, context_scope) = if b.replace_all || !b.drops.is_empty() {
        (
            SourceMode::Replace,
            DeclScope::base(SYSTEM_SCHEMA_NAMESPACE),
        )
    } else {
        (SourceMode::Merge, scope)
    };
    let declared = declared_context_wtxn(wtxn, context_scope)?;
    let validated = validate_with(&parsed, &declared).map_err(SchemaReplayError::Validation)?;
    if b.replace_all {
        let redeclared =
            resolve_redeclarations(wtxn, &validated, b.space, b.created_at_unix_nanos)?;
        predicate_drop_schema_declared(wtxn, scope, &redeclared.predicates)?;
        relation_type_drop_schema_declared(wtxn, scope, &redeclared.relation_types)?;
        extractor_drop_declared(wtxn, scope)?;
    }
    for target in &b.drops {
        match target.kind {
            PREDICATE => {
                predicate_drop_one(wtxn, scope, &target.name)?;
            }
            RELATION_TYPE => {
                relation_type_drop_one(wtxn, scope, &target.name)?;
            }
            kind => return Err(SchemaReplayError::UnknownDropKind(kind)),
        }
    }
    schema_upload_with_mode(wtxn, &validated, b.space, b.created_at_unix_nanos, mode)?;
    Ok(())
}

struct ReplayedStatementPhase {
    scope: RowScope,
    lsn: Lsn,
    prepared_at: u64,
}

impl ReplayedStatementPhase {
    fn new(scope: RowScope, lsn: u64, prepared_at: u64) -> Self {
        Self {
            scope,
            lsn: Lsn(lsn),
            prepared_at,
        }
    }

    fn already_published(
        &self,
        txn: &StatementWriteTransaction,
    ) -> Result<bool, MetadataSinkError> {
        txn.covers_replayed_phase(self.scope, self.lsn)
            .map_err(transient)
    }

    fn publish(
        &self,
        txn: &StatementWriteTransaction,
        db: &MetadataDb,
    ) -> Result<(), MetadataSinkError> {
        let keys = db.entity_keys(self.scope).ok();
        txn.stage_statement_publication(
            self.scope,
            self.lsn,
            0,
            self.prepared_at,
            keys.as_deref()
                .map(|keys| keys as &dyn crate::SubjectDataKeys),
        )
        .map_err(transient)?;
        Ok(())
    }
}

impl MetadataDb {
    /// Apply and publish one scoped graph WAL member exactly once.
    pub fn replay_graph_member(
        &self,
        scope: RowScope,
        lsn: u64,
        prepared_at: u64,
        apply: impl FnOnce(&StatementWriteTransaction) -> Result<bool, MetadataSinkError>,
    ) -> Result<(), MetadataSinkError> {
        let phase = ReplayedStatementPhase::new(scope, lsn, prepared_at);
        let txn = self.statement_write_txn().map_err(transient)?;
        if !phase.already_published(&txn)? && txn.with_graph_versions(scope, transient, apply)? {
            phase.publish(&txn, self)?;
        }
        self.bump_next_lsn_in_txn(&txn, lsn)?;
        txn.commit().map_err(transient)
    }
}

impl MetadataDb {
    /// Replay an `EntityCreate` body: rebuild the identity row, its tag
    /// computed under the store's tag generation at the record's position,
    /// and re-seal its first mention, so the replayed entity carries the
    /// tag and the name the write produced in that position's order.
    fn apply_entity_create(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_entity_create(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_create decode: {e}")))?;
        // The WAL body carries the owning scope — recovery re-stamps the
        // exact same one.
        let scope = b.scope();
        let id = b.entity_id();
        let entity_type = b.entity_type();
        let attributes = if b.mention.attributes_blob.is_empty() {
            AttributeIntent::Unchanged
        } else {
            AttributeIntent::Set(b.mention.attributes_blob.clone())
        };
        let mention = b.mention.to_mention(attributes);
        let keys = self
            .entity_keys(scope)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_create keys: {e}")))?;
        let keys = &*keys;
        self.replay_graph_member(scope, lsn, timestamp_ns, |wtxn| {
            let mut accepted = false;
            let owner = entity_row_owner(wtxn, id)?;
            if names_another_tenants_row(owner, scope) {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?id,
                    refusal = "entity belongs to another tenant",
                    "replayed entity create refused at write time; skipping",
                );
                return Ok(false);
            }
            let outcome = if owner.is_some() {
                entity_mention_record(wtxn, keys, id, &mention)
            } else {
                entity_put(wtxn, keys, scope, id, entity_type, &mention)
            };
            match outcome {
                Ok(()) => accepted = true,
                Err(e) if entity_rejection_is_replayable(&e) => {
                    // A create the write path refused writes nothing and
                    // is logged at warn with its LSN and its entity id —
                    // the only handle an operator has on the write that
                    // produced the record. The spelling is NOT logged: it
                    // is the subject's content, and a log line is not one
                    // of the places it is allowed to be.
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        skipped_id = ?id,
                        entity_type = ?entity_type,
                        refusal = %e,
                        "replayed entity create refused at write time; skipping",
                    );
                }
                Err(e) => {
                    return Err(MetadataSinkError::Corruption(format!("entity_put: {e}")));
                }
            }
            Ok(accepted)
        })
    }

    /// Replay an `EntityTombstone` body via `entity_tombstone`.
    ///
    /// Idempotent on re-replay: the row persists after a tombstone (the
    /// flag is set, indexes are torn down), so re-running tears down
    /// already-absent index keys (a redb `remove` no-op) and re-sets the
    /// flag.
    ///
    /// Replay retires only a row the record's own tenant owns. A tombstone
    /// naming an entity in another `(namespace, space)` is refused the way
    /// the write path refused it — the row it names stays active — and a
    /// tombstone naming no row writes nothing. Either way nothing is
    /// written, one warning names the LSN and the entity id, and the boot
    /// completes.
    fn apply_entity_tombstone(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_entity_tombstone(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_tombstone decode: {e}")))?;
        let id = EntityId::from(b.id);
        self.replay_graph_member(b.scope(), lsn, timestamp_ns, |wtxn| {
            let mut accepted = false;
            let owner = entity_row_owner(wtxn, id)?;
            if names_another_tenants_row(owner, b.scope()) {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?id,
                    at_unix_nanos = b.at_unix_nanos,
                    refusal = "entity belongs to another tenant",
                    "replayed entity tombstone refused at write time; skipping",
                );
            } else {
                let keys = self.entity_keys(b.scope()).map_err(|e| {
                    MetadataSinkError::Corruption(format!("entity_tombstone keys: {e}"))
                })?;
                match entity_tombstone(wtxn, &*keys, id) {
                    Ok(_) => accepted = true,
                    Err(e) if entity_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?id,
                            at_unix_nanos = b.at_unix_nanos,
                            refusal = %e,
                            "replayed entity tombstone refused at write time; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "entity_tombstone: {e}"
                        )));
                    }
                }
            }
            Ok(accepted)
        })
    }

    /// Replay an `EntityUpdate` body: record the mention it carried.
    ///
    /// There is no row state to rewrite — the row holds no name — so the
    /// replay is the same single write the live path made, keyed on
    /// `(entity, instant, subject, memory)` and therefore idempotent on
    /// re-replay without a timestamp guard.
    ///
    /// Replay records the mention only when the row it names belongs to
    /// the record's own tenant. An update naming an entity in another
    /// `(namespace, space)` is refused the way the write path refused it,
    /// and one naming no row writes nothing. Either way one warning names
    /// the LSN and the entity id, and the boot completes.
    fn apply_entity_update(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_entity_update(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_update decode: {e}")))?;
        let id = EntityId::from(b.id);
        let keys = self
            .entity_keys(b.scope())
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_update keys: {e}")))?;
        let keys = &*keys;
        self.replay_graph_member(b.scope(), lsn, timestamp_ns, |wtxn| {
            let mut accepted = false;
            let owner = entity_row_owner(wtxn, id)?;
            if names_another_tenants_row(owner, b.scope()) || owner.is_none() {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?id,
                    refusal = if owner.is_none() {
                        "entity absent"
                    } else {
                        "entity belongs to another tenant"
                    },
                    "replayed entity update refused at write time; skipping",
                );
            } else {
                let attributes = AttributeIntent::Set(b.mention.attributes_blob.clone());
                let mention = b.mention.to_mention(attributes);
                match entity_mention_record(wtxn, keys, id, &mention) {
                    Ok(()) => accepted = true,
                    Err(e) if entity_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?id,
                            refusal = %e,
                            "replayed entity update refused at write time; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "entity_mention_record: {e}"
                        )));
                    }
                }
            }
            Ok(accepted)
        })
    }

    /// Replay a `SchemaUpdate` body: re-parse + re-validate the DSL blob,
    /// then `schema_upload`. Idempotent: skips when this scope already holds
    /// the version (otherwise `schema_upload`'s auto-increment would mint a
    /// duplicate on re-replay).
    ///
    /// The scope is part of the key. Versions count per `(namespace, space)`,
    /// so a space's first document is version 1 just as the namespace base's
    /// was — checking `(namespace, version)` alone would find the base's row
    /// and skip the space's replay, and that space's schema would never be
    /// applied.
    fn apply_schema_update(&self, lsn: u64, body: &[u8]) -> Result<(), MetadataSinkError> {
        let b =
            decode_schema_update(body).map_err(|e| SchemaReplayError::from(e).into_sink_error())?;
        let already = {
            let rtxn = self.read_txn().map_err(transient)?;
            schema_get(&rtxn, DeclScope::space(&b.namespace, b.space), b.version)
                .map_err(|e| SchemaReplayError::from(e).into_sink_error())?
                .is_some()
        };
        if already {
            return self.bump_next_lsn(lsn);
        }

        let wtxn = self.db().begin_write().map_err(transient)?;
        if let Err(error) = replay_schema_update(&wtxn, &b) {
            drop(wtxn);
            if schema_rejection_is_replayable(&error) {
                let SchemaReplayDisposition::Refusal(refusal) = error.disposition() else {
                    unreachable!("a replayable rejection has a refusal class");
                };
                self.bump_next_lsn(lsn)?;
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    namespace = b.namespace.as_str(),
                    space_id = %format_args!("{:032x}", u128::from_be_bytes(b.space)),
                    version = b.version,
                    refusal,
                    "replayed schema update was refused by the apply rules; skipping",
                );
                return Ok(());
            }
            return Err(error.into_sink_error());
        }
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay an `EntityMerge` body via `merge_entity` (survivor=target,
    /// merged=source), guarded by `merged_into` for re-replay safety.
    ///
    /// Replay merges only rows the record's own tenant owns, both of them. A
    /// merge naming an entity in another `(namespace, space)` is refused the
    /// way the write path refused it — both rows stay independent — and one
    /// warning names the LSN and the two ids. The boot completes either way.
    ///
    /// # Why a rejection here is not corruption
    ///
    /// This took a shard down and kept it down:
    ///
    /// ```text
    /// metadata sink rejected record at LSN 445: corruption:
    /// merge_entity: entity EntityId(01a1d06f-…) is tombstoned
    /// ```
    ///
    /// The sequence that produced it was merge → unmerge → tombstone, every
    /// step accepted by the live engine. Metadata is durable per record (each
    /// apply commits its own redb transaction) while `durable_lsn` only
    /// advances at a checkpoint, so replay re-runs every record since the
    /// last one against a store that already holds ALL of their effects —
    /// including the tombstone written at a LATER LSN than this merge.
    /// `merge_entity` then re-applies a WRITE-PATH rule ("neither side may be
    /// tombstoned") to state from after the fact, and refuses.
    ///
    /// The `merged_into` guard above cannot catch it: after the unmerge the
    /// row looks exactly as it did before the merge, so state alone cannot
    /// distinguish "already applied" from "never applied". Only an LSN
    /// watermark could, and metadata's is not usable as one here — the same
    /// `recover()` pass rebuilds the arena, which would then skip records it
    /// still needs.
    ///
    /// So the rejection is tolerated instead, exactly as the duplicate and
    /// unknown-type cases are in `apply_entity_create`. The second cause is
    /// the same one named there: the WAL journals the attempt BEFORE the
    /// apply decides whether it is legal, so a merge the write path refused
    /// is in the log too and replays forever.
    fn apply_entity_merge(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_entity_merge(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_merge decode: {e}")))?;
        let survivor = EntityId::from(b.target);
        let merged = EntityId::from(b.source);
        let actor = if b.actor_kind == 0 {
            MergeActor::System
        } else {
            MergeActor::Space(b.actor_space)
        };
        self.replay_graph_member(b.scope(), lsn, timestamp_ns, |wtxn| {
            let mut accepted = false;
            // Both endpoints are the record's to merge, or neither is: the
            // survivor adopts the merged row's edges, statements and the
            // mentions a read unions into it, so either row belonging to
            // another tenant would move that tenant's data across the wall.
            let foreign = names_another_tenants_row(entity_row_owner(wtxn, survivor)?, b.scope())
                || names_another_tenants_row(entity_row_owner(wtxn, merged)?, b.scope());
            // Idempotent re-replay: skip if `merged` already points at
            // `survivor` (the merge already ran).
            let already = entity_identity_get_inside_wtxn(wtxn, merged)
                .map_err(|e| MetadataSinkError::Corruption(format!("entity_merge lookup: {e}")))?
                .and_then(|e| e.merged_into())
                == Some(survivor);
            if foreign {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    survivor = ?survivor,
                    merged = ?merged,
                    error = "entity belongs to another tenant",
                    "replayed entity merge no longer applies; skipping",
                );
            } else if !already {
                match merge_entity(
                    wtxn,
                    survivor,
                    merged,
                    b.confidence,
                    b.reason.clone(),
                    actor,
                    crate::entity::merge::MergeAuthority::Reviewer,
                    b.grace_seconds,
                    b.at_unix_nanos,
                ) {
                    Ok(_) => accepted = true,
                    Err(e) if merge_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            survivor = ?survivor,
                            merged = ?merged,
                            error = %e,
                            "replayed entity merge no longer applies; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!("merge_entity: {e}")));
                    }
                }
            }
            Ok(accepted)
        })
    }

    /// Replay an `EntityUnmerge` body via `unmerge_entity` (guarded by
    /// `merged_into` so a re-replay of an already-unmerged entity skips).
    ///
    /// Replay reverses only a merge the record's own tenant owns. An unmerge
    /// naming an entity in another `(namespace, space)` is refused the way
    /// the write path refused it — the merge stands — and one warning names
    /// the LSN and the merged id. The boot completes either way.
    fn apply_entity_unmerge(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_entity_unmerge(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_unmerge decode: {e}")))?;
        let merged = EntityId::from(b.merged);
        let actor = if b.actor_kind == 0 {
            MergeActor::System
        } else {
            MergeActor::Space(b.actor_space)
        };
        self.replay_graph_member(b.scope(), lsn, timestamp_ns, |wtxn| {
            let mut accepted = false;
            // The merged row's survivor shares its scope (a merge never
            // crosses tenants), so the merged row's owner settles both.
            let foreign = names_another_tenants_row(entity_row_owner(wtxn, merged)?, b.scope());
            let still_merged = entity_identity_get_inside_wtxn(wtxn, merged)
                .map_err(|e| MetadataSinkError::Corruption(format!("entity_unmerge lookup: {e}")))?
                .and_then(|e| e.merged_into())
                .is_some();
            if foreign {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    merged = ?merged,
                    error = "entity belongs to another tenant",
                    "replayed entity unmerge no longer applies; skipping",
                );
            } else if still_merged {
                // Same reasoning as `apply_entity_merge`: a rejection here is
                // this record meeting state that moved on, or an attempt the
                // write path refused and the WAL journalled anyway.
                match unmerge_entity(wtxn, merged, actor, b.at_unix_nanos) {
                    Ok(_) => accepted = true,
                    Err(e) if merge_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            merged = ?merged,
                            error = %e,
                            "replayed entity unmerge no longer applies; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "unmerge_entity: {e}"
                        )));
                    }
                }
            }
            Ok(accepted)
        })
    }

    /// Replay an `EntityRename` body via `entity_rename` (alias-trail).
    ///
    /// Replay renames only a row the record's own tenant owns. A rename
    /// naming an entity in another `(namespace, space)` is refused the way
    /// the write path refused it — the row keeps its canonical name and its
    /// alias trail — and a rename naming no row writes nothing. Either way
    /// one warning names the LSN and the entity id, and the boot completes.
    fn apply_entity_rename(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_entity_rename(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_rename decode: {e}")))?;
        let id = EntityId::from(b.id);
        let keys = self
            .entity_keys(b.scope())
            .map_err(|e| MetadataSinkError::Corruption(format!("entity_rename keys: {e}")))?;
        let keys = &*keys;
        self.replay_graph_member(b.scope(), lsn, timestamp_ns, |wtxn| {
            let mut accepted = false;
            let owner = entity_row_owner(wtxn, id)?;
            if names_another_tenants_row(owner, b.scope()) || owner.is_none() {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    skipped_id = ?id,
                    refusal = if owner.is_none() {
                        "entity absent"
                    } else {
                        "entity belongs to another tenant"
                    },
                    "replayed entity rename refused at write time; skipping",
                );
            } else {
                // Idempotent on re-replay without a name guard:
                // `entity_rename` short-circuits to the mention write when
                // the tag it computes is already the row's own, and the
                // mention is keyed on `(entity, instant, subject, memory)`.
                let mention = b.mention.to_mention(AttributeIntent::Unchanged);
                match entity_rename(wtxn, keys, id, &mention) {
                    Ok(()) => accepted = true,
                    Err(e) if entity_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?id,
                            refusal = %e,
                            "replayed entity rename refused at write time; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!("entity_rename: {e}")));
                    }
                }
            }
            Ok(accepted)
        })
    }

    /// Replay a `StatementCreate` body. Re-resolves the predicate when the
    /// schemaless intern hint is present (deterministic in LSN order),
    /// writes the overflow evidence row the statement cites, then
    /// `statement_create`s the row and stamps `IMPLICIT_PREDICATE` —
    /// mirroring the live apply path.
    fn apply_statement_create(
        &self,
        lsn: u64,
        prepared_at: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_statement_create(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("statement_create decode: {e}")))?;
        let overflow = b
            .pinned_overflow()
            .map_err(|e| MetadataSinkError::Corruption(format!("statement_create: {e}")))?;
        let mut s = statement_from_metadata(&b.meta).ok_or_else(|| {
            MetadataSinkError::Corruption(
                "statement_create: statement_from_metadata returned None".into(),
            )
        })?;
        // The WAL body's `meta` is the full StatementMetadata, so it
        // carries the owning scope verbatim.
        let scope = b.meta.scope();
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let phase = ReplayedStatementPhase::new(scope, lsn, prepared_at);
        if phase.already_published(&wtxn)? {
            return Ok(());
        }
        wtxn.with_statement_versions(|wtxn| {
            // The overflow row goes in BEFORE the create and OUTSIDE the
            // already-present guard. Before, because `statement_create`
            // reads it — `insert_new_statement` walks it to build
            // `statements_by_evidence`, and a create that cannot read it
            // fails after inserting the primary row, committing a statement
            // with no citations, no chain row and no embed-queue entry.
            // Outside, because on the live path the row and the statement
            // commit in SEPARATE transactions, so a statement row already
            // being present is no evidence that the row it cites is.
            if let Some((id, entries)) = &overflow {
                evidence_overflow_put(wtxn, scope, *id, entries, s.extracted_at_unix_nanos)
                    .map_err(|e| {
                        MetadataSinkError::Corruption(format!("evidence_overflow_put: {e}"))
                    })?;
            }
            // Idempotent re-replay: skip if the row is already present.
            let already = {
                let t = wtxn.open_statement_rows().map_err(transient)?;
                let g = t.get(&s.id.to_bytes()).map_err(transient)?;
                g.is_some()
            };
            if !already {
                if let Some((namespace, name)) = &b.predicate_intern_hint {
                    // The statement row carries the scope the create ran
                    // under, so replay re-interns there. Re-interning at the
                    // namespace base would plant a space's own vocabulary
                    // where every sibling space resolves it.
                    let pid = predicate_intern_or_get(
                        wtxn,
                        DeclScope::space(namespace, scope.space_id_bytes),
                        name,
                        /* first_seen_lsn */ 0,
                        s.extracted_at_unix_nanos,
                    )
                    .map_err(|e| {
                        MetadataSinkError::Corruption(format!("predicate_intern_or_get: {e}"))
                    })?;
                    s.predicate = pid;
                }
                // The WAL body row carries the per-utterance session; replay
                // it so the recovered statement keeps its session grouping
                // (statement_from_metadata drops it — brain-core has no slot).
                // DANGLING REFERENCES ARE SKIPPED, NOT FATAL.
                //
                // A statement points at three things it does not own: its
                // subject entity, its object entity, and its predicate. Each
                // can be absent on replay for a reason that is not corruption.
                //
                // SUBJECT / OBJECT — `apply_entity_create` above skips a
                // create the API refused, so a subject can be absent BY OUR
                // OWN DOING. `statement_create` then refuses with
                // `UnknownSubject`, and mapped to `Corruption` that bricks the
                // shard one record after the skip saved it. Making the entity
                // skip non-fatal without this arm would move the failure, not
                // remove it. The same applies without any skip upstream: the
                // WAL journals attempts, so a statement about an entity whose
                // create was refused is in the log too.
                //
                // PREDICATE — unlike entity types, predicates ARE dropped and
                // re-interned by a destructive schema phase
                // (`predicate_drop_schema_declared`), and ids come back
                // different. Statements already in the log keep pointing at
                // the id the predicate used to have.
                //
                // In every case not writing the row reproduces what the live
                // path believes; refusing to boot does not. The guard above
                // means a statement that DID materialise is skipped before we
                // get here, so nothing already durable is dropped.
                let keys = self.entity_keys(scope).ok();
                let created = wtxn
                    .authored_citations(scope, &s, keys.as_deref().map(|keys| keys as _))
                    .and_then(|citations| {
                        let id = statement_create(
                            wtxn,
                            scope,
                            b.meta.session(),
                            &s,
                            s.extracted_at_unix_nanos,
                        )?;
                        wtxn.attach_authored_citations(scope, id, &citations)?;
                        Ok(id)
                    });
                match created {
                    Ok(id) => {
                        if b.predicate_intern_hint.is_some() {
                            stamp_implicit_predicate(wtxn, id)?;
                        }
                        phase.publish(wtxn, self)?;
                    }
                    Err(e) if statement_rejection_is_replayable(&e) => {
                        // Every rejection the write path can itself produce is
                        // replayable here. A record reaches the WAL before the
                        // metadata apply decides on it, so a write the server
                        // refused is still on disk and meets the same refusal on
                        // replay. Treating that as corruption aborts recovery and
                        // the shard never starts again — one rejected client
                        // write would permanently prevent boot.
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            skipped_id = ?s.id,
                            error = %e,
                            "replayed statement create no longer applies; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "statement_create: {e}"
                        )));
                    }
                }
            }
            self.bump_next_lsn_in_txn(wtxn, lsn)?;
            Ok(())
        })?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay a `StatementSupersede` body: flip the old row's chain and
    /// write the new statement, via `statement_supersede`.
    fn apply_statement_supersede(
        &self,
        lsn: u64,
        prepared_at: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_statement_supersede(body).map_err(|e| {
            MetadataSinkError::Corruption(format!("statement_supersede decode: {e}"))
        })?;
        let overflow = b
            .pinned_overflow()
            .map_err(|e| MetadataSinkError::Corruption(format!("statement_supersede: {e}")))?;
        let new_s = statement_from_metadata(&b.new).ok_or_else(|| {
            MetadataSinkError::Corruption(
                "statement_supersede: statement_from_metadata returned None".into(),
            )
        })?;
        let old_id = StatementId::from(b.old_id);
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let phase = ReplayedStatementPhase::new(b.new.scope(), lsn, prepared_at);
        if phase.already_published(&wtxn)? {
            return Ok(());
        }
        wtxn.with_statement_versions(|wtxn| {
            // The replacement's overflow evidence, on the same terms as a
            // create's: `statement_supersede` inserts the new row through
            // `insert_new_statement`, which reads it.
            if let Some((id, entries)) = &overflow {
                evidence_overflow_put(
                    wtxn,
                    b.new.scope(),
                    *id,
                    entries,
                    new_s.extracted_at_unix_nanos,
                )
                .map_err(|e| {
                    MetadataSinkError::Corruption(format!("evidence_overflow_put: {e}"))
                })?;
            }
            // Idempotent re-replay: the new statement already existing
            // means the supersession (including the old row's flip) already
            // ran.
            let already = {
                let t = wtxn.open_statement_rows().map_err(transient)?;
                let g = t.get(&new_s.id.to_bytes()).map_err(transient)?;
                g.is_some()
            };
            if !already {
                let scope = b.new.scope();
                let keys = self.entity_keys(scope).ok();
                let updated = wtxn
                    .authored_citations(scope, &new_s, keys.as_deref().map(|keys| keys as _))
                    .and_then(|citations| {
                        let id = statement_supersede(
                            wtxn,
                            scope,
                            b.new.session(),
                            old_id,
                            &new_s,
                            b.at_unix_nanos,
                        )?;
                        wtxn.attach_authored_citations(scope, id, &citations)
                    });
                match updated {
                    Ok(()) => phase.publish(wtxn, self)?,
                    Err(e) if statement_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            old = ?old_id,
                            new = ?new_s.id,
                            error = %e,
                            "replayed statement supersede no longer applies; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "statement_supersede: {e}"
                        )));
                    }
                }
            }
            self.bump_next_lsn_in_txn(wtxn, lsn)?;
            Ok(())
        })?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay a `StatementTombstone` body via `statement_tombstone`.
    ///
    /// Replay retires only a row the record's own tenant owns. A tombstone
    /// naming a statement in another `(namespace, space)` is refused the way
    /// the write path refused it — the row it names stays current — and a
    /// tombstone naming no row writes nothing. Either way one warning names
    /// the LSN and the statement id, and the boot completes.
    fn apply_statement_tombstone(
        &self,
        lsn: u64,
        prepared_at: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_statement_tombstone(body).map_err(|e| {
            MetadataSinkError::Corruption(format!("statement_tombstone decode: {e}"))
        })?;
        let id = StatementId::from(b.id);
        let reason = TombstoneReason::from_u8(b.reason).unwrap_or(TombstoneReason::UserRequest);
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let phase = ReplayedStatementPhase::new(b.scope(), lsn, prepared_at);
        if phase.already_published(&wtxn)? {
            return Ok(());
        }
        wtxn.with_statement_versions(|wtxn| {
            let before = {
                let t = wtxn.open_statement_rows().map_err(transient)?;
                let row = t.get(&id.to_bytes()).map_err(transient)?;
                row.map(|g| g.value())
            };
            if names_another_tenants_row(before.as_ref().map(StatementMetadata::scope), b.scope()) {
                tracing::warn!(
                    target: "brain_metadata::recovery",
                    lsn,
                    statement = ?id,
                    error = "statement belongs to another tenant",
                    "replayed statement tombstone no longer applies; skipping",
                );
            } else {
                // A retracted row is physically reclaimed, so the record that
                // retired it can outlive the row it names.
                match statement_tombstone(wtxn, id, reason, b.at_unix_nanos) {
                    Ok(()) => {
                        let after = {
                            let rows = wtxn.open_statement_rows().map_err(transient)?;
                            let row = rows.get(&id.to_bytes()).map_err(transient)?;
                            row.map(|g| g.value())
                        };
                        if before != after {
                            phase.publish(wtxn, self)?;
                        }
                    }
                    Err(e) if statement_rejection_is_replayable(&e) => {
                        tracing::warn!(
                            target: "brain_metadata::recovery",
                            lsn,
                            statement = ?id,
                            error = %e,
                            "replayed statement tombstone no longer applies; skipping",
                        );
                    }
                    Err(e) => {
                        return Err(MetadataSinkError::Corruption(format!(
                            "statement_tombstone: {e}"
                        )));
                    }
                }
            }
            self.bump_next_lsn_in_txn(wtxn, lsn)?;
            Ok(())
        })?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    // -----------------------------------------------------------------
    // The three currency-moving operations (§6c).
    // -----------------------------------------------------------------
    //
    // Before these arms existed the three operations mapped to no WAL
    // payload at all, so their durability rode the redb commit's fsync
    // and a restore replayed the log straight past them: a claim an
    // operator retroactively voided came back not voided, a contest an
    // operator resolved came back contested, and a re-tiered claim came
    // back at its old tier.

    /// Replay a `StatementResolveConflict` body: close the contest over
    /// the pinned cell in favour of the pinned survivor, via
    /// `contest_resolve` — the same primitive the live apply calls.
    ///
    /// The contest's MEMBERSHIP is re-derived rather than pinned, and §4
    /// is what licenses that: the contest row is written by `resolve_cell`
    /// inside `statement_create`, which replay re-executes in
    /// `(ns_epoch, LSN)` order, so the contest reached here is
    /// reconstructed rather than read. A pinned claim list would make this
    /// a state patch over a set the log no longer agrees with, which §4b
    /// refuses.
    ///
    /// Three states the contest row can be in, three outcomes:
    ///
    ///   * **pending** — resolve it, which is the record's whole effect;
    ///   * **already resolved** — the record already landed. Silent:
    ///     replaying it twice must be indistinguishable from once, and a
    ///     warning on every boot is a difference;
    ///   * **absent** — no contest was ever opened over the cell, so the
    ///     write path refused the operation (`apply_resolve_conflict`
    ///     answers `NotFound`) and replay reproduces the refusal with one
    ///     warning naming the LSN and the survivor.
    fn apply_statement_resolve_conflict(
        &self,
        lsn: u64,
        prepared_at: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_statement_resolve_conflict(body).map_err(|e| {
            MetadataSinkError::Corruption(format!("statement_resolve_conflict decode: {e}"))
        })?;
        let subject = EntityId::from(b.subject);
        let predicate = brain_core::PredicateId(b.predicate_id);
        let survivor = StatementId::from(b.survivor);
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let phase = ReplayedStatementPhase::new(b.scope(), lsn, prepared_at);
        if phase.already_published(&wtxn)? {
            return Ok(());
        }
        wtxn.with_statement_versions(|wtxn| {
            let outcome = {
                let t = wtxn
                    .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
                    .map_err(transient)?;
                let row: Option<ContradictionAudit> = t
                    .get(&contest_index_key(b.scope(), subject, predicate))
                    .map_err(transient)?
                    .map(|g| g.value());
                row.map(|r| r.outcome)
            };
            match outcome {
                Some(o) if o == contradiction_outcome::PENDING => {
                    match contest_resolve(
                        wtxn,
                        b.scope(),
                        subject,
                        predicate,
                        survivor,
                        b.at_unix_nanos,
                    ) {
                        Ok(()) => phase.publish(wtxn, self)?,
                        Err(e) if statement_rejection_is_replayable(&e) => {
                            tracing::warn!(
                                target: "brain_metadata::recovery",
                                lsn,
                                survivor = ?survivor,
                                refusal = %e,
                                "replayed conflict resolution no longer applies; skipping",
                            );
                        }
                        Err(e) => {
                            return Err(MetadataSinkError::Corruption(format!(
                                "contest_resolve: {e}"
                            )));
                        }
                    }
                }
                // Already closed: the record's effect is durable.
                Some(_) => {}
                None => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        survivor = ?survivor,
                        refusal = "no contest over the survivor's cell",
                        "replayed conflict resolution no longer applies; skipping",
                    );
                }
            }
            self.bump_next_lsn_in_txn(wtxn, lsn)?;
            Ok(())
        })?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay a `StatementVoid` body: collapse the target's interval, mark
    /// it never-valid, and reproduce every `valid_to` revert the live void
    /// performed — via `void_statement`, the one implementation both
    /// callers share.
    ///
    /// The reverts come off the record (§7a's "the void therefore reverts
    /// every `valid_to` it caused"), never from a scan: the void's own
    /// first step clears each displaced row's `superseded_by`, so a replay
    /// that re-derived the set would find it empty and leave every
    /// displaced claim truncated by an interval that never existed.
    ///
    /// A record whose target is already voided writes nothing — which is
    /// what makes a second replay indistinguishable from the first, and in
    /// particular keeps the reverts from running twice.
    fn apply_statement_void(
        &self,
        lsn: u64,
        prepared_at: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_statement_void(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("statement_void decode: {e}")))?;
        let id = StatementId::from(b.id);
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let phase = ReplayedStatementPhase::new(b.scope(), lsn, prepared_at);
        if phase.already_published(&wtxn)? {
            return Ok(());
        }
        wtxn.with_statement_versions(|wtxn| {
            match void_statement(
                wtxn,
                b.scope(),
                id,
                b.caused_end_unix_nanos,
                &b.displaced,
                b.at_unix_nanos,
            ) {
                Ok(VoidOutcome::Voided { .. }) => phase.publish(wtxn, self)?,
                Ok(VoidOutcome::AlreadyVoided) => {}
                Err(e) if statement_rejection_is_replayable(&e) => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        statement = ?id,
                        refusal = %e,
                        "replayed retroactive invalidation no longer applies; skipping",
                    );
                }
                Err(e) => {
                    return Err(MetadataSinkError::Corruption(format!(
                        "void_statement: {e}"
                    )));
                }
            }
            self.bump_next_lsn_in_txn(wtxn, lsn)?;
            Ok(())
        })?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay a `StatementRetier` body: move the claim to the tier the
    /// record names, via `retier_statement`.
    ///
    /// §12a makes a tier immutable after write, so this record is the only
    /// thing that can restore an operator's decision — and because a tier
    /// gates directive creation and the engine's prompt fence, a replay
    /// that skipped it would silently restore a security state the
    /// operator moved.
    ///
    /// A row already at the record's tier is left alone, so replaying the
    /// record twice is indistinguishable from replaying it once.
    fn apply_statement_retier(
        &self,
        lsn: u64,
        prepared_at: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_statement_retier(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("statement_retier decode: {e}")))?;
        let id = StatementId::from(b.id);
        let new_tier = tier_from_byte(b.new_tier).ok_or_else(|| {
            MetadataSinkError::Corruption(format!(
                "statement_retier: tier byte {} names no trust tier",
                b.new_tier
            ))
        })?;
        let wtxn = self.statement_write_txn().map_err(transient)?;
        let phase = ReplayedStatementPhase::new(b.scope(), lsn, prepared_at);
        if phase.already_published(&wtxn)? {
            return Ok(());
        }
        wtxn.with_statement_versions(|wtxn| {
            match retier_statement(wtxn, b.scope(), id, new_tier, b.at_unix_nanos) {
                Ok(RetierOutcome::Retiered { .. }) => phase.publish(wtxn, self)?,
                Ok(RetierOutcome::AlreadyAtTier(_)) => {}
                Err(e) if statement_rejection_is_replayable(&e) => {
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        statement = ?id,
                        refusal = %e,
                        "replayed re-tier no longer applies; skipping",
                    );
                }
                Err(e) => {
                    return Err(MetadataSinkError::Corruption(format!(
                        "retier_statement: {e}"
                    )));
                }
            }
            self.bump_next_lsn_in_txn(wtxn, lsn)?;
            Ok(())
        })?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

/// Whether a `merge_entity` / `unmerge_entity` rejection during replay means
/// the record no longer applies, rather than that the store is damaged.
///
/// The split is business rule vs substrate. Every variant below is a rule the
/// WRITE path enforces, and a replay can meet it for two reasons that are
/// both normal:
///
///   * a later record, already durable in metadata, moved the state on — the
///     entity was tombstoned, merged elsewhere, or unmerged since;
///   * the write path refused the call at the time, and the WAL had already
///     journalled the attempt (it records intent before legality is decided),
///     so the refusal replays forever.
///
/// In both cases the record's effect is either already present or was never
/// meant to land, and failing recovery over it trades the whole shard for
/// nothing — the failure is permanent, because the record replays on every
/// boot and there is no repair path.
///
/// Storage, table, trigram, edge and nested entity-op faults are deliberately
/// NOT here. Those say the substrate is wrong rather than that the world
/// moved on, and recovery should still refuse to come up on them.
fn merge_rejection_is_replayable(e: &EntityMergeOpError) -> bool {
    match e {
        EntityMergeOpError::Tombstoned(_)
        | EntityMergeOpError::AlreadyMerged(_, _)
        | EntityMergeOpError::NotMerged(_)
        | EntityMergeOpError::EntityNotFound(_)
        | EntityMergeOpError::AuditMissing(_)
        | EntityMergeOpError::SelfMerge
        | EntityMergeOpError::JudgedDistinct { .. }
        | EntityMergeOpError::TypeMismatch { .. }
        | EntityMergeOpError::LowConfidence(_)
        | EntityMergeOpError::OutOfGracePeriod
        | EntityMergeOpError::BoundExceeded(_) => true,
        EntityMergeOpError::Storage(_)
        | EntityMergeOpError::Table(_)
        | EntityMergeOpError::TrigramOp(_)
        | EntityMergeOpError::EdgeOp(_)
        | EntityMergeOpError::EdgeKey(_)
        | EntityMergeOpError::EntityOp(_)
        | EntityMergeOpError::Review(_)
        | EntityMergeOpError::RelationOp(_)
        | EntityMergeOpError::StatementOp(_) => false,
    }
}

/// Whether an entity-op rejection during replay means the record does not
/// apply, rather than that the store is damaged.
///
/// The WAL records a mutation before the apply rules on it, so a mutation the
/// API refused is in the log carrying the same bytes as one it accepted.
/// Replay reproduces the refusal by skipping the record: the invariant the
/// refusal protects is already held by the state that legitimately holds it,
/// and refusing to boot instead retires the whole shard over one request the
/// API handled correctly, on every boot, with no repair path.
///
/// A canonical name taken by a different id, and an entity type the registry
/// does not hold, are both refusals the write path hands its caller.
///
/// An absent row is one too. A create the API refused is journalled and
/// skipped on replay, so every later record naming that id — update, rename,
/// tombstone — meets no row; a merge redirects the id it retires, and entity
/// reclamation removes the row outright. In each case the record's effect was
/// never meant to land, or has already been superseded by state that is
/// durable.
///
/// Storage, table and trigram faults stay corruption, and so does a
/// merge-redirect cycle: those say the substrate is wrong rather than that
/// the request was.
fn entity_rejection_is_replayable(e: &EntityOpError) -> bool {
    match e {
        EntityOpError::NotFound(_)
        | EntityOpError::Tombstoned(_)
        | EntityOpError::Merged { .. }
        | EntityOpError::UnknownEntityType(_)
        | EntityOpError::DuplicateNameTag { .. }
        | EntityOpError::MentionCap { .. } => true,
        // A missing key is not a refused request: it says this space's
        // key source is absent, and replaying entity writes without it
        // would silently produce unnamed rows.
        EntityOpError::Key(_)
        // Replay files the spelling its WAL body carried; it never hands
        // an unnamed entity to a write. Meeting one says the record is wrong.
        | EntityOpError::Unnamed(_)
        // Citation rows and their secondary indexes are storage invariants,
        // not request-level refusals. Never advance replay past damage here.
        | EntityOpError::MentionStorage(_)
        | EntityOpError::MentionIndexCorrupt
        | EntityOpError::Storage(_)
        | EntityOpError::Table(_)
        | EntityOpError::TrigramOp(_)
        | EntityOpError::MergeProposal(_)
        | EntityOpError::MergeRedirectCycle(_) => false,
    }
}

/// Whether a statement-op rejection during replay means the record no longer
/// applies, rather than that the store is damaged.
///
/// The sibling of [`merge_rejection_is_replayable`], and reachable by a
/// route that is ordinary rather than exotic: a RETRACTED statement's row is
/// physically removed by the reclaim sweep (`extractor::sweep`, for
/// `RETRACT` and `RETENTION_EXPIRED` tombstones). Once it is gone, the
/// supersede and tombstone records that still name it replay against
/// nothing and return `NotFound`. The sweep itself already tolerates
/// exactly that — it counts a missing row as `skipped` — and recovery has
/// more reason to, not less: the sweep loses one row, recovery loses the
/// shard, on every boot, with no repair path.
///
/// Schema movement reaches the same place. Dropping a predicate leaves
/// every statement record naming it replaying into `UnknownPredicate`.
///
/// Decode, storage, table and kind-registry faults stay corruption. A missing
/// resident memory also stops recovery: a successful live write can lose its
/// memory residence later, so skipping would discard a previously accepted
/// statement.
fn statement_rejection_is_replayable(e: &StatementOpError) -> bool {
    match e {
        StatementOpError::NotFound(_)
        | StatementOpError::AlreadyExists(_)
        | StatementOpError::AlreadySuperseded(_, _)
        | StatementOpError::AlreadyTombstoned(_)
        | StatementOpError::UnknownPredicate(_)
        | StatementOpError::UnknownSubject(_)
        | StatementOpError::UnknownObjectEntity(_)
        | StatementOpError::ObjectEntityTypeMismatch { .. }
        | StatementOpError::SubjectEntityTypeMismatch { .. }
        | StatementOpError::EventCannotSupersede
        | StatementOpError::KindMismatch { .. }
        | StatementOpError::SubjectMismatch
        | StatementOpError::PredicateMismatch
        | StatementOpError::Contested { .. }
        | StatementOpError::InvalidArgument(_) => true,
        StatementOpError::Storage(_)
        | StatementOpError::Table(_)
        | StatementOpError::Kind(_)
        | StatementOpError::DecodeFailed
        | StatementOpError::UnknownEvidenceMemory(_)
        | StatementOpError::PredicateOp(_)
        | StatementOpError::EntityOp(_) => false,
    }
}

/// The tenant that owns the entity row `id` names, or `None` when the store
/// holds no such row. Read inside the caller's write transaction, so every
/// entity replay path rules on the same state it is about to mutate.
fn entity_row_owner(
    wtxn: &WriteTransaction,
    id: EntityId,
) -> Result<Option<RowScope>, MetadataSinkError> {
    let t = wtxn.open_table(ENTITIES_TABLE).map_err(transient)?;
    let row: Option<EntityMetadata> = t.get(&id.to_bytes()).map_err(transient)?.map(|g| g.value());
    Ok(row.map(|row| row.scope()))
}

/// OR the `IMPLICIT_PREDICATE` flag into a just-created statement row,
/// inside the caller's write txn. Mirrors the live apply path's
/// schemaless-create stamp.
fn stamp_implicit_predicate(
    wtxn: &StatementWriteTransaction,
    id: StatementId,
) -> Result<(), MetadataSinkError> {
    let key = id.to_bytes();
    let existing: Option<StatementMetadata> = {
        let t = wtxn.open_statement_rows().map_err(transient)?;
        let g = t.get(&key).map_err(transient)?;
        g.map(|guard| guard.value())
    };
    if let Some(mut row) = existing {
        if row.set_flag(statement_flags::IMPLICIT_PREDICATE) {
            let mut t = wtxn.open_statement_rows_mut().map_err(transient)?;
            t.put_graph_row(&key, &row).map_err(transient)?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Registry (space / session) recovery.
//
// Registry rows are derived/recomputable view state; every helper is
// idempotent, so re-replay above the checkpoint is a no-op.
// ---------------------------------------------------------------------------

impl MetadataDb {
    /// Replay a `SpaceCreate` body via `registry::space_create` (idempotent).
    ///
    /// A create into a space whose key a purge destroyed provisions nothing and
    /// completes the boot: there is no such thing as a space without a key, the
    /// destruction is irreversible, and the write path refused the same create
    /// when it was made.
    fn apply_space_create(&self, lsn: u64, body: &[u8]) -> Result<(), MetadataSinkError> {
        let b = decode_space_create(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("space_create decode: {e}")))?;
        let wtxn = self.db().begin_write().map_err(transient)?;
        {
            match crate::registry::space_create(
                &wtxn,
                self.space_keys(),
                b.namespace_id,
                b.space_id,
                b.space_string.clone(),
                b.created_at_unix_nanos,
                b.metadata.clone(),
            ) {
                Ok(_) => {}
                Err(e) if registry_rejection_is_replayable(&e) => {
                    // The space string is the tenant's own content and is not
                    // logged; the ids are what an operator traces the write by,
                    // spelled as the key tree spells them.
                    let scope = RowScope::from_bytes(b.namespace_id, b.space_id);
                    let (_, space) = crate::registry::keys::keystore_names(scope);
                    tracing::warn!(
                        target: "brain_metadata::recovery",
                        lsn,
                        namespace_id = b.namespace_id,
                        space_id = %space,
                        refusal = %e,
                        "replayed space create names a space whose key was destroyed; skipping",
                    );
                }
                Err(e) => {
                    return Err(MetadataSinkError::Corruption(format!("space_create: {e}")));
                }
            }
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }

    /// Replay a `SpaceDelete` body via `registry::space_delete_registry`
    /// (idempotent — deleting an already-gone space is a no-op).
    fn apply_space_delete(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        body: &[u8],
    ) -> Result<(), MetadataSinkError> {
        let b = decode_space_delete(body)
            .map_err(|e| MetadataSinkError::Corruption(format!("space_delete decode: {e}")))?;
        let wtxn = self.statement_write_txn().map_err(transient)?;
        {
            crate::registry::space_delete_registry(
                &wtxn,
                // A replayed SpaceDelete drops the purged space's retrieval
                // aids too, when this store has a cache attached. The shard
                // store replay runs with none — the cache is a per-namespace
                // sibling file — so a replay there reaches no aid, which is
                // the same limit the name-tag half of replay has and is noted
                // in the restart-reconstruction table rather than hidden.
                self.aids(),
                self.space_keys(),
                // Replay holds no handle to the namespace's credential
                // store, so a replayed delete erases no provider
                // override. The live apply reaches the same limit; a
                // caller holding that store removes them.
                None,
                b.namespace_id,
                b.space_id,
                // The destruction record is stamped in milliseconds; the
                // WAL record's own instant is the one the purge happened
                // at, so a replay records the same moment.
                timestamp_ns / 1_000_000,
            )
            .map_err(|e| MetadataSinkError::Corruption(format!("space_delete: {e}")))?;
            self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        }
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

impl super::PhaseReplay for MetadataDb {
    fn apply_phase_body(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        record: &PhaseBodyRecord,
    ) -> Result<(), MetadataSinkError> {
        use brain_storage::wal::kinds::WalRecordKind;
        match record.kind {
            WalRecordKind::EntityCreate => {
                self.apply_entity_create(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::EntityUpdate => {
                self.apply_entity_update(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::EntityRename => {
                self.apply_entity_rename(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::EntityMerge => self.apply_entity_merge(lsn, timestamp_ns, &record.body),
            WalRecordKind::EntityUnmerge => {
                self.apply_entity_unmerge(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::EntityTombstone => {
                self.apply_entity_tombstone(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::StatementCreate => {
                self.apply_statement_create(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::StatementSupersede => {
                self.apply_statement_supersede(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::StatementTombstone => {
                self.apply_statement_tombstone(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::SchemaUpdate => self.apply_schema_update(lsn, &record.body),
            WalRecordKind::SpaceCreate => self.apply_space_create(lsn, &record.body),
            WalRecordKind::SpaceDelete => self.apply_space_delete(lsn, timestamp_ns, &record.body),
            // The three currency-moving operations (§6c).
            WalRecordKind::StatementResolveConflict => {
                self.apply_statement_resolve_conflict(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::StatementVoid => {
                self.apply_statement_void(lsn, timestamp_ns, &record.body)
            }
            WalRecordKind::StatementRetier => {
                self.apply_statement_retier(lsn, timestamp_ns, &record.body)
            }
            // `Audit`, an extractor/resolution audit entry, carries no
            // durable state and is the only phase body this sink
            // advances past.
            WalRecordKind::Audit => self.bump_next_lsn(lsn),
            // Every phase body must have an explicit replay policy.
            other => Err(MetadataSinkError::Corruption(format!(
                "WAL record kind {other:?} (0x{:02X}) at LSN {lsn} carries a phase body \
                 this build does not replay; skipping it would lose whatever state it moved",
                other.as_u8()
            ))),
        }
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use crate::tables::scope::DeclScope;
    use crate::test_support::FixtureGraphWrite;
    use brain_core::{Entity, EntityId, EntityType};
    use redb::ReadableTable;
    use tempfile::TempDir;

    use super::{entity_rejection_is_replayable, EntityOpError, MetadataSinkError};
    use crate::db::MetadataDb;
    use crate::entity::ops::{entity_get, entity_put_named, normalize_name, MAX_ENTITY_MENTIONS};
    use crate::recovery::phase_bodies::{
        encode_entity_create, encode_entity_tombstone, EntityTombstoneBody,
    };
    use crate::tables::entity::flags;
    use crate::tables::entity_mention::{fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT};

    const NOW: u64 = 1_700_000_000_000_000_000;

    /// The key source every fixture in this module writes and reads
    /// through. Fixed material, so a tag computed in one replay matches
    /// one computed in the next.
    fn keys() -> InMemoryEntityKeys {
        fixture_entity_keys()
    }

    /// Attach `keys()` to a freshly opened store. Every entity replay
    /// needs a key source: the identity row carries only a tag, and a
    /// replay has to re-seal the spelling the WAL body carried.
    fn with_keys(db: MetadataDb) -> MetadataDb {
        db.with_entity_keys(std::sync::Arc::new(keys()))
    }

    /// The mention body a create or an update replay carries.
    fn mention_body(spelling: &str, at: u64) -> crate::recovery::phase_bodies::MentionBody {
        crate::recovery::phase_bodies::MentionBody {
            subject: FIXTURE_SUBJECT.to_bytes(),
            session_id: brain_core::SessionId::NONE.raw(),
            memory_id: brain_core::MemoryId::from_raw(1).to_be_bytes(),
            recorded_at_unix_nanos: at,
            spelling: spelling.to_owned(),
            attributes_blob: Vec::new(),
        }
    }

    /// The spelling of a fixture entity. Every fixture here is built named.
    fn fixture_name(e: &Entity) -> &str {
        e.canonical_name
            .as_deref()
            .expect("a fixture entity is named")
    }

    /// An entity-create body for `e`, named by the fixture subject.
    fn create_body(e: &Entity, scope: RowScope) -> Vec<u8> {
        encode_entity_create(&crate::recovery::phase_bodies::EntityCreateBody::new(
            e.id,
            scope,
            e.entity_type,
            mention_body(fixture_name(e), NOW),
        ))
    }

    use crate::tables::scope::RowScope;
    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    /// Another space inside the fixtures' namespace — a sibling app of the
    /// same tenant.
    fn sibling_space_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xCD; 16])
    }

    /// Another namespace entirely, at the space the fixtures own.
    fn other_namespace_scope() -> RowScope {
        RowScope::from_bytes(7, [0xAB; 16])
    }

    /// An entity-tombstone record issued by `issuer`.
    fn entity_tombstone_from(issuer: RowScope, id: EntityId, at_unix_nanos: u64) -> Vec<u8> {
        encode_entity_tombstone(&EntityTombstoneBody {
            id: id.to_bytes(),
            namespace_id: issuer.namespace_id,
            space_id: issuer.space_id_bytes,
            at_unix_nanos,
        })
    }

    /// An entity-tombstone record issued by the tenant that owns every row
    /// these fixtures write. A record naming a row in a different scope is
    /// refused on replay, so a fixture that means "this tenant retires its
    /// own row" has to say so.
    fn own_entity_tombstone(id: EntityId, at_unix_nanos: u64) -> Vec<u8> {
        entity_tombstone_from(test_scope(), id, at_unix_nanos)
    }

    /// An entity-update record issued by `issuer`: the new canonical name,
    /// with the alias list and attributes left empty.
    fn entity_update_from(
        issuer: RowScope,
        id: EntityId,
        canonical_name: &str,
        at_unix_nanos: u64,
    ) -> Vec<u8> {
        use crate::recovery::phase_bodies::{encode_entity_update, EntityUpdateBody};
        encode_entity_update(&EntityUpdateBody {
            id: id.to_bytes(),
            namespace_id: issuer.namespace_id,
            space_id: issuer.space_id_bytes,
            mention: mention_body(canonical_name, at_unix_nanos),
        })
    }

    /// An entity-rename record issued by `issuer`.
    fn entity_rename_from(
        issuer: RowScope,
        id: EntityId,
        new_canonical_name: &str,
        at_unix_nanos: u64,
    ) -> Vec<u8> {
        use crate::recovery::phase_bodies::{encode_entity_rename, EntityRenameBody};
        encode_entity_rename(&EntityRenameBody {
            id: id.to_bytes(),
            namespace_id: issuer.namespace_id,
            space_id: issuer.space_id_bytes,
            mention: mention_body(new_canonical_name, at_unix_nanos),
        })
    }

    /// An entity-merge record issued by `issuer`, folding `source` into
    /// `target` at a confidence the write path accepts.
    fn entity_merge_from(
        issuer: RowScope,
        source: EntityId,
        target: EntityId,
        at_unix_nanos: u64,
    ) -> Vec<u8> {
        use crate::recovery::phase_bodies::{encode_entity_merge, EntityMergeBody};
        encode_entity_merge(&EntityMergeBody {
            source: source.to_bytes(),
            target: target.to_bytes(),
            namespace_id: issuer.namespace_id,
            space_id: issuer.space_id_bytes,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos,
            confidence: 0.95,
            reason: "duplicate".into(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        })
    }

    /// An entity-unmerge record issued by `issuer`.
    fn entity_unmerge_from(issuer: RowScope, merged: EntityId, at_unix_nanos: u64) -> Vec<u8> {
        use crate::recovery::phase_bodies::{encode_entity_unmerge, EntityUnmergeBody};
        encode_entity_unmerge(&EntityUnmergeBody {
            merged: merged.to_bytes(),
            namespace_id: issuer.namespace_id,
            space_id: issuer.space_id_bytes,
            actor_kind: 0,
            actor_space: [0u8; 16],
            at_unix_nanos,
        })
    }

    /// A statement-tombstone record issued by `issuer`.
    fn statement_tombstone_from(
        issuer: RowScope,
        id: brain_core::StatementId,
        reason: u8,
        at_unix_nanos: u64,
    ) -> Vec<u8> {
        crate::recovery::phase_bodies::encode_statement_tombstone(
            &crate::recovery::phase_bodies::StatementTombstoneBody {
                id: id.to_bytes(),
                namespace_id: issuer.namespace_id,
                space_id: issuer.space_id_bytes,
                reason,
                at_unix_nanos,
            },
        )
    }

    /// The statement sibling of [`own_entity_tombstone`].
    fn own_statement_tombstone(
        id: brain_core::StatementId,
        reason: u8,
        at_unix_nanos: u64,
    ) -> Vec<u8> {
        statement_tombstone_from(test_scope(), id, reason, at_unix_nanos)
    }

    fn fresh_db(dir: &TempDir) -> MetadataDb {
        with_keys(
            crate::test_support::open_fixture_store(
                dir.path().join("metadata.redb"),
                test_scope().namespace_id,
            )
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            )),
        )
    }

    /// A store whose space key source the test still holds, so a fixture can
    /// purge a space the way a tenant does.
    fn db_with_space_keys(
        dir: &TempDir,
    ) -> (
        MetadataDb,
        std::sync::Arc<crate::registry::keys::InMemorySpaceKeys>,
    ) {
        let space_keys = std::sync::Arc::new(crate::registry::keys::InMemorySpaceKeys::new());
        let db = with_keys(
            crate::test_support::open_fixture_store(
                dir.path().join("metadata.redb"),
                test_scope().namespace_id,
            )
            .with_space_keys(space_keys.clone()),
        );
        (db, space_keys)
    }

    fn space_create_body(scope: RowScope) -> Vec<u8> {
        crate::recovery::phase_bodies::encode_space_create(
            &crate::recovery::phase_bodies::SpaceCreateBody {
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                space_string: "u:ab".into(),
                created_at_unix_nanos: NOW,
                metadata: None,
            },
        )
    }

    /// A space_create for a purged space must not brick the shard.
    ///
    /// The tenant purged the space, then called create. The engine refused the
    /// create — no key unwraps and no name tag is computable — and the caller
    /// saw it fail. The WAL journals the attempt before the apply rules on it,
    /// so the record is in the log all the same, and replay used to abort on
    /// it as `Corruption`:
    ///
    ///     metadata sink rejected record at LSN 31: corruption: space_create:
    ///     space key: keystore: space key 9d26df85… was destroyed by
    ///     destruction record 1
    ///
    /// Unbootable permanently, with no repair path, from a request the engine
    /// handled correctly.
    #[test]
    fn a_space_create_for_a_purged_space_is_skipped_not_fatal() {
        use crate::registry::keys::SpaceKeys as _;
        let dir = TempDir::new().unwrap();
        let (db, space_keys) = db_with_space_keys(&dir);
        let scope = test_scope();
        let (namespace, space) = crate::registry::keys::keystore_names(scope);
        space_keys
            .destroy_space_key(&namespace, &space, 1)
            .expect("the purge destroys the space key");

        db.apply_space_create(31, &space_create_body(scope))
            .expect("a create for a purged space must be skipped, not abort the shard");

        let rtxn = db.read_txn().unwrap();
        assert!(
            crate::registry::space_get(&rtxn, scope.namespace_id, scope.space_id_bytes)
                .unwrap()
                .is_none(),
            "no registry row may be provisioned for a space with no key",
        );
    }

    /// The skip stays narrow: a create whose space key can be minted still
    /// provisions the space. Without this, "skip on error" could quietly
    /// become "provision nothing" and the test above would still pass.
    #[test]
    fn a_space_create_with_a_mintable_key_still_provisions() {
        let dir = TempDir::new().unwrap();
        let (db, _space_keys) = db_with_space_keys(&dir);
        let scope = test_scope();

        db.apply_space_create(31, &space_create_body(scope))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(
            crate::registry::space_get(&rtxn, scope.namespace_id, scope.space_id_bytes)
                .unwrap()
                .is_some(),
            "a create with a mintable key must still write its registry row",
        );
    }

    /// Damaged bytes are still corruption. The tolerance above covers a record
    /// whose effect is impossible, never a record this build cannot read.
    #[test]
    fn a_damaged_space_create_body_still_aborts_recovery() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let err = db
            .apply_space_create(31, &[0xFF, 0x00, 0x13, 0x37])
            .expect_err("an undecodable body is damage, not a refusal");
        assert!(
            matches!(err, MetadataSinkError::Corruption(ref m) if m.contains("space_create decode")),
            "expected Corruption naming the decode, got {err:?}",
        );
    }

    /// The fail-stop half of the registry contract. A redb fault and a
    /// deployment with no key material are damage an operator repairs; only a
    /// destroyed space key is an effect that can never be produced again.
    #[test]
    fn registry_substrate_faults_are_fail_stop_and_a_purged_key_is_a_skip() {
        use crate::registry::keys::SpaceKeyError;
        use crate::registry::RegistryError;
        for substrate in [
            RegistryError::Storage(redb::StorageError::Corrupted("page".into())),
            RegistryError::Table(redb::TableError::TableDoesNotExist("spaces".into())),
            RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial),
            RegistryError::SpaceKey(SpaceKeyError::WrongScope {
                held_namespace: "1".into(),
                held_space: "aa".into(),
                namespace: "1".into(),
                space: "bb".into(),
            }),
        ] {
            assert!(
                !super::registry_rejection_is_replayable(&substrate),
                "{substrate} is damage an operator repairs, not an impossible effect",
            );
        }
        let purged = RegistryError::SpaceKey(SpaceKeyError::Keystore(
            brain_crypto::KeystoreError::SpaceKeyDestroyed {
                key_id: brain_crypto::KeyId::space_key("1", "ab"),
                seq: 1,
            },
        ));
        assert!(
            super::registry_rejection_is_replayable(&purged),
            "a destroyed space key is never re-minted, so the record can never apply",
        );
    }

    fn person_entity(canonical: &str) -> Entity {
        let mut e = Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            canonical.to_owned(),
            normalize_name(canonical),
            NOW,
        );
        e.aliases = vec!["priya".into(), "p. patel".into()];
        e
    }

    /// A create naming an unregistered entity type must not brick the shard.
    ///
    /// This is the shape that actually took a shard down. The WAL journals a
    /// create BEFORE the apply decides whether it is legal, so a create naming
    /// an unregistered `entity_type` — which `entity_put` refuses and the
    /// caller sees fail — is in the log all the same. Replay used to abort on
    /// it as `Corruption`:
    ///
    ///     metadata sink rejected record at LSN 180: corruption: entity_put:
    ///     entity type EntityTypeId(100) is not registered
    ///
    /// Unbootable permanently, from a request the API handled correctly —
    /// exactly the failure `a_create_refused_at_write_time_is_skipped_not_fatal`
    /// was written for, reached by a different door.
    #[test]
    fn a_create_naming_a_deleted_type_is_skipped_not_fatal() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        // A type id the system-schema bootstrap never registers — the same
        // id, 100, that the live failure named.
        let ghost = brain_core::EntityTypeId::from(100u32);
        let mut orphan = person_entity("Vendor Row");
        orphan.entity_type = ghost;
        let orphan_id = orphan.id;

        let body = create_body(&orphan, test_scope());
        db.apply_entity_create(180, NOW, &body)
            .expect("a create naming a dropped type must be skipped, not abort the shard");

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_get(&rtxn, &keys(), orphan_id).unwrap().is_none(),
            "the row must NOT be materialised under an unregistered type",
        );
    }

    /// The skip above must stay narrow: a create naming a type that DOES
    /// exist still materialises. Without this, "skip on error" could quietly
    /// become "drop every entity" and the test above would still pass.
    #[test]
    fn a_create_naming_a_live_type_still_materialises() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Priya Patel");
        let id = e.id;

        let body = create_body(&e, test_scope());
        db.apply_entity_create(181, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_get(&rtxn, &keys(), id).unwrap().is_some(),
            "a create with a registered type must still be written",
        );
    }

    #[test]
    fn entity_create_replays_into_row_and_indexes() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Priya Patel");
        let id = e.id;

        let body = create_body(&e, test_scope());
        db.apply_entity_create(10, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), id)
            .unwrap()
            .expect("entity present");
        assert_eq!(
            got.canonical_name.as_deref(),
            Some("Priya Patel"),
            "the replay re-sealed the mention, so the entity is named again"
        );
        assert_eq!(got.entity_type, EntityType::PERSON_ID);
        assert_eq!(
            crate::entity::ops::entity_lookup_by_name_tag(
                &rtxn,
                &keys(),
                test_scope(),
                EntityType::PERSON_ID,
                "Priya Patel"
            )
            .unwrap(),
            Some(id),
            "and the tag index row the constraint runs over is back"
        );
    }

    /// A create the API already REFUSED must not brick the shard on replay.
    ///
    /// The WAL logs an attempt before the apply decides whether it is legal,
    /// so a duplicate `CREATE` that the caller got a 409 for is in the log
    /// too — with a freshly minted id and a canonical name that was already
    /// taken. `entity_create_double_replay_is_idempotent` above covers the
    /// SAME id replayed twice, which the id guard catches. This is the other
    /// shape, and it used to abort recovery as `Corruption`:
    ///
    ///     metadata sink rejected record at LSN 48: corruption: entity_put:
    ///     duplicate canonical_name "crashprobe" ...
    ///
    /// Which made the shard unbootable permanently — the record replays every
    /// boot, with no repair path, from a request the API handled correctly.
    #[test]
    fn a_create_refused_at_write_time_is_skipped_not_fatal() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        // The create that succeeded and owns the name.
        let winner = person_entity("Priya Patel");
        let winner_id = winner.id;
        let winner_body = create_body(&winner, test_scope());
        db.apply_entity_create(10, NOW, &winner_body).unwrap();

        // The duplicate attempt: SAME canonical name, DIFFERENT id, exactly
        // as the write path mints it before the apply refuses.
        let refused = person_entity("Priya Patel");
        let refused_id = refused.id;
        assert_ne!(refused_id, winner_id, "the attempt carries its own id");
        let refused_body = create_body(&refused, test_scope());

        db.apply_entity_create(11, NOW, &refused_body)
            .expect("a refused create must be skipped on replay, not abort the shard");

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_get(&rtxn, &keys(), refused_id).unwrap().is_none(),
            "the refused attempt must NOT be materialised — its caller got a 409"
        );
        let kept = entity_get(&rtxn, &keys(), winner_id)
            .unwrap()
            .expect("the legitimate owner survives");
        assert_eq!(kept.canonical_name.as_deref(), Some("Priya Patel"));
    }

    #[test]
    fn entity_create_double_replay_is_idempotent() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Priya Patel");
        let id = e.id;
        let body = create_body(&e, test_scope());

        db.apply_entity_create(10, NOW, &body).unwrap();
        // Second apply (re-replay) must not error on the duplicate name
        // tag and must leave state unchanged: the mention is keyed on
        // (entity, instant, subject, memory), so it overwrites itself.
        db.apply_entity_create(10, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), id)
            .unwrap()
            .expect("entity present");
        assert_eq!(got.canonical_name.as_deref(), Some("Priya Patel"));
        assert_eq!(
            crate::entity::ops::entity_mentions(&rtxn, id)
                .unwrap()
                .len(),
            1,
            "a re-replay adds no second mention"
        );
    }

    #[test]
    fn entity_tombstone_replays_and_is_idempotent() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Priya Patel");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let body = own_entity_tombstone(id, NOW + 999);
        db.apply_entity_tombstone(11, NOW, &body).unwrap();
        // Re-replay: still succeeds (row persists, teardown is a no-op).
        db.apply_entity_tombstone(11, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), id)
            .unwrap()
            .expect("row persists");
        assert!(got.flags & flags::TOMBSTONED != 0);
    }

    /// The whole lane in one record: a tombstone naming an entity the write
    /// path refused must not fail the boot.
    ///
    /// The absent row is recovery's own correct doing one record earlier —
    /// `a_create_refused_at_write_time_is_skipped_not_fatal` skips the
    /// create, so every later record naming that id meets no row. Failing
    /// here would move the unbootable shard one LSN along instead of
    /// removing it.
    #[test]
    fn a_tombstone_for_a_refused_create_is_skipped_not_fatal() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        // The create that owns the name, and the duplicate attempt the write
        // path refused — the exact pair the API produces.
        let winner = person_entity("Priya Patel");
        let winner_id = winner.id;
        db.apply_entity_create(10, NOW, &create_body(&winner, test_scope()))
            .unwrap();
        let refused = person_entity("Priya Patel");
        let refused_id = refused.id;
        db.apply_entity_create(11, NOW, &create_body(&refused, test_scope()))
            .unwrap();

        db.apply_entity_tombstone(12, NOW, &own_entity_tombstone(refused_id, NOW + 5))
            .expect("a refused tombstone must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_get(&rtxn, &keys(), refused_id).unwrap().is_none(),
            "replay must not invent a row for the entity the write path refused",
        );
        let kept = entity_get(&rtxn, &keys(), winner_id)
            .unwrap()
            .expect("the legitimate owner survives");
        assert_eq!(kept.flags & flags::TOMBSTONED, 0, "and is not retired");
    }

    /// What an operator sees when a refused entity tombstone replays: one
    /// warning on the recovery target naming the LSN, the entity id and the
    /// refusal. Those are the only handles on the write that produced the
    /// record, so a silent skip would leave the refusal untraceable.
    #[test]
    fn a_refused_entity_tombstone_leaves_the_operator_one_traceable_warning() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let absent = EntityId::new();

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_tombstone(77, NOW, &own_entity_tombstone(absent, NOW + 5))
        });
        outcome.expect("a refused tombstone must not fail the boot");

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("77"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{absent:?}")).as_deref()
        );
        assert!(
            warning
                .field("refusal")
                .is_some_and(|r| r.contains("not found")),
            "the refusal text is what tells the operator why, got {:?}",
            warning.field("refusal"),
        );
    }

    /// The tenant wall on an entity tombstone replay. A record naming a row
    /// another space owns retires nothing and the row stays active; the
    /// owner's own record, replayed in the same pass, still retires its row.
    /// The operator gets exactly one warning, naming the LSN, the entity id
    /// and the refusal — the only handles on the write that produced it.
    #[test]
    fn an_entity_tombstone_from_a_sibling_space_is_skipped_and_the_owners_applies() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let defended = person_entity("Defended Row");
        let retired = person_entity("Retired Row");
        let (defended_id, retired_id) = (defended.id, retired.id);
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&defended, &retired] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_tombstone(
                50,
                NOW,
                &entity_tombstone_from(sibling_space_scope(), defended_id, NOW + 5),
            )?;
            db.apply_entity_tombstone(51, NOW, &own_entity_tombstone(retired_id, NOW + 6))
        });
        outcome.expect("a cross-tenant tombstone must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), defended_id)
                .unwrap()
                .expect("the owner's row survives")
                .flags
                & flags::TOMBSTONED,
            0,
            "replay must not retire a row the record's tenant does not own",
        );
        assert_ne!(
            entity_get(&rtxn, &keys(), retired_id)
                .unwrap()
                .expect("a tombstoned entity keeps its row")
                .flags
                & flags::TOMBSTONED,
            0,
            "the owner's own tombstone still applies",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("50"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("refusal"),
            Some("entity belongs to another tenant"),
        );
    }

    /// The namespace half of the entity wall — the outer boundary. A record
    /// from another namespace retires nothing even when it names the same
    /// space the row lives in.
    #[test]
    fn an_entity_tombstone_from_another_namespace_is_skipped() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Defended Row");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert_eq!(
            other_namespace_scope().space_id_bytes,
            test_scope().space_id_bytes,
            "the space must match, so only the namespace can refuse this",
        );

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_tombstone(
                52,
                NOW,
                &entity_tombstone_from(other_namespace_scope(), id, NOW + 5),
            )
        });
        outcome.expect("a cross-namespace tombstone must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), id).unwrap().unwrap().flags & flags::TOMBSTONED,
            0,
            "the namespace is the tenant wall and is never relaxed",
        );
    }

    /// No scope value is a wildcard. A record carrying the system namespace
    /// and the all-zero space reaches only rows those exact values own, not
    /// every row in the store.
    #[test]
    fn an_entity_tombstone_with_a_zero_scope_reaches_no_other_tenants_row() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Defended Row");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_tombstone(53, NOW, &entity_tombstone_from(zero, id, NOW + 5))
        });
        outcome.expect("a zero-scope tombstone must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), id).unwrap().unwrap().flags & flags::TOMBSTONED,
            0,
            "a default scope owns the rows it owns, and no others",
        );
    }

    /// A structurally damaged record still fails the boot. The skip covers
    /// refusals, not bytes recovery cannot read.
    #[test]
    fn an_undecodable_tombstone_record_still_fails_the_boot() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let err = db
            .apply_entity_tombstone(10, NOW, &[0xFF, 0x00, 0x13, 0x37])
            .expect_err("an undecodable body is damage, not a refusal");
        assert!(
            matches!(err, MetadataSinkError::Corruption(ref m) if m.contains("entity_tombstone decode")),
            "expected Corruption naming the decode, got {err:?}",
        );
    }

    /// The fail-stop half of the entity contract. A storage or table fault
    /// is damage an operator repairs, and a merge-redirect cycle is a
    /// corrupted redirect chain — neither is a refusal the API ever handed a
    /// caller, so each must keep aborting recovery.
    #[test]
    fn storage_faults_are_fail_stop_and_refusals_are_skips() {
        let id = EntityId::new();
        for substrate in [
            EntityOpError::Storage(redb::StorageError::Corrupted("page".into())),
            EntityOpError::Table(redb::TableError::TableDoesNotExist("entities".into())),
            EntityOpError::MergeRedirectCycle(id),
        ] {
            assert!(
                !entity_rejection_is_replayable(&substrate),
                "{substrate} is damage an operator repairs, not a refused request",
            );
        }
        for refusal in [
            EntityOpError::NotFound(id),
            EntityOpError::Tombstoned(id),
            EntityOpError::MentionCap {
                entity: id,
                max: MAX_ENTITY_MENTIONS,
            },
            EntityOpError::Merged {
                id,
                into: EntityId::new(),
            },
            EntityOpError::UnknownEntityType(brain_core::EntityTypeId::from(9_999)),
            EntityOpError::DuplicateNameTag {
                type_id: EntityType::PERSON_ID,
                existing: id,
            },
        ] {
            assert!(
                entity_rejection_is_replayable(&refusal),
                "{refusal} is a refusal the write path hands its caller",
            );
        }
    }

    #[test]
    fn entity_op_storage_faults() {
        let id = EntityId::new();
        for corruption in [
            EntityOpError::MentionStorage(
                crate::tables::entity_mention::MentionStorageError::OrphanCitation,
            ),
            EntityOpError::MentionIndexCorrupt,
        ] {
            assert!(
                !entity_rejection_is_replayable(&corruption),
                "{corruption} is citation storage damage, not a refused request",
            );
        }

        assert!(entity_rejection_is_replayable(&EntityOpError::MentionCap {
            entity: id,
            max: MAX_ENTITY_MENTIONS,
        }));
    }

    #[test]
    fn earlier_mutations_replay_without_writes_after_tombstone_and_merge() {
        use crate::entity::ops::entity_mentions;

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let retired = person_entity("Retired");
        let source = person_entity("Merged");
        let target = person_entity("Survivor");
        let wtxn = db.write_txn().unwrap();
        for entity in [&retired, &source, &target] {
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                entity,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        db.apply_entity_tombstone(20, NOW, &own_entity_tombstone(retired.id, NOW + 10))
            .unwrap();
        db.apply_entity_merge(
            21,
            NOW,
            &entity_merge_from(test_scope(), source.id, target.id, NOW + 11),
        )
        .unwrap();

        db.apply_entity_update(
            18,
            NOW,
            &entity_update_from(test_scope(), retired.id, "Earlier Update", NOW + 1),
        )
        .unwrap();
        db.apply_entity_rename(
            19,
            NOW,
            &entity_rename_from(test_scope(), source.id, "Earlier Rename", NOW + 2),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        for id in [retired.id, source.id] {
            assert_eq!(entity_mentions(&rtxn, id).unwrap().len(), 1);
        }
    }

    #[test]
    fn an_update_for_a_refused_create_is_skipped_not_fatal() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let absent = EntityId::new();

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_update(
                10,
                NOW,
                &entity_update_from(test_scope(), absent, "Priya P. Patel", NOW + 60),
            )
        });
        outcome.expect("a refused update must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity absent"),
            "an absent row is its own refusal, distinct from a tenant refusal",
        );

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_get(&rtxn, &keys(), absent).unwrap().is_none(),
            "replay must not invent the row the update names",
        );
    }

    #[test]
    fn a_rename_for_a_refused_create_is_skipped_not_fatal() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let absent = EntityId::new();

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_rename(
                10,
                NOW,
                &entity_rename_from(test_scope(), absent, "Priya P. Patel", NOW + 60),
            )
        });
        outcome.expect("a refused rename must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity absent"),
            "an absent row is its own refusal, distinct from a tenant refusal",
        );

        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_get(&rtxn, &keys(), absent).unwrap().is_none(),
            "replay must not invent the row the rename names",
        );
    }

    /// A rename the write path refused — the target name is held by another
    /// entity — is skipped, and both rows keep the names they legitimately
    /// hold.
    #[test]
    fn a_rename_onto_a_taken_name_is_skipped_not_fatal() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let holder = person_entity("Priya Patel");
        let mover = person_entity("Ravi Shah");
        let mover_id = mover.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &holder,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &mover,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        use crate::recovery::phase_bodies::{encode_entity_rename, EntityRenameBody};
        db.apply_entity_rename(
            10,
            NOW,
            &encode_entity_rename(&EntityRenameBody {
                id: mover_id.to_bytes(),
                namespace_id: test_scope().namespace_id,
                space_id: test_scope().space_id_bytes,
                mention: mention_body("Priya Patel", NOW + 60),
            }),
        )
        .expect("a refused rename must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), mover_id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Ravi Shah"),
            "the refused rename leaves the mover's name alone",
        );
        assert_eq!(
            entity_get(&rtxn, &keys(), holder.id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Priya Patel"),
        );
    }

    #[test]
    fn entity_update_replays_and_is_idempotent() {
        use crate::recovery::phase_bodies::{encode_entity_update, EntityUpdateBody};
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Priya Patel");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let body = encode_entity_update(&EntityUpdateBody {
            id: id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            mention: mention_body("Priya P. Patel", NOW + 60),
        });
        db.apply_entity_update(12, NOW, &body).unwrap();
        // Re-replay: the mention is keyed on (entity, instant, subject,
        // memory), so a second apply overwrites its own row. No guard and
        // no churn.
        db.apply_entity_update(12, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), id)
            .unwrap()
            .expect("entity present");
        assert_eq!(
            got.canonical_name.as_deref(),
            Some("Priya Patel"),
            "an update adds a spelling; the displayed name stays with the \
             earliest surviving mention"
        );
        assert_eq!(
            got.aliases,
            vec!["Priya P. Patel".to_string()],
            "the new spelling is rendered as an alias, from its own mention"
        );
        assert_eq!(
            crate::entity::ops::entity_mentions(&rtxn, id)
                .unwrap()
                .len(),
            2,
            "two mentions, not one overwritten row"
        );
    }

    #[test]
    fn an_update_refused_at_write_time_is_skipped_not_fatal() {
        use crate::recovery::phase_bodies::{encode_entity_update, EntityUpdateBody};
        use crate::tables::next_lsn::NEXT_LSN_TABLE;

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let winner = person_entity("Priya Patel");
        let winner_id = winner.id;
        let target = person_entity("Other Person");
        let target_id = target.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &winner,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &target,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let body = encode_entity_update(&EntityUpdateBody {
            id: target_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            mention: mention_body(fixture_name(&winner), NOW + 60),
        });
        db.apply_entity_update(42, NOW, &body)
            .expect("a refused update must be skipped on replay, not abort the shard");

        let rtxn = db.read_txn().unwrap();
        let kept_winner = entity_get(&rtxn, &keys(), winner_id)
            .unwrap()
            .expect("winner present");
        assert_eq!(kept_winner.canonical_name.as_deref(), Some("Priya Patel"));
        let kept_target = entity_get(&rtxn, &keys(), target_id)
            .unwrap()
            .expect("target present");
        assert_eq!(kept_target.canonical_name.as_deref(), Some("Other Person"));
        let next_lsn = rtxn
            .open_table(NEXT_LSN_TABLE)
            .unwrap()
            .get(&())
            .unwrap()
            .expect("next_lsn advanced")
            .value();
        assert_eq!(next_lsn, 43);
    }

    #[test]
    fn a_rename_refused_at_write_time_is_skipped_not_fatal() {
        use crate::recovery::phase_bodies::{encode_entity_rename, EntityRenameBody};
        use crate::tables::next_lsn::NEXT_LSN_TABLE;

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let winner = person_entity("Priya Patel");
        let winner_id = winner.id;
        let target = person_entity("Other Person");
        let target_id = target.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &winner,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &target,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let body = encode_entity_rename(&EntityRenameBody {
            id: target_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            mention: mention_body(fixture_name(&winner), NOW + 60),
        });
        db.apply_entity_rename(42, NOW, &body)
            .expect("a refused rename must be skipped on replay, not abort the shard");

        let rtxn = db.read_txn().unwrap();
        let kept_winner = entity_get(&rtxn, &keys(), winner_id)
            .unwrap()
            .expect("winner present");
        assert_eq!(kept_winner.canonical_name.as_deref(), Some("Priya Patel"));
        let kept_target = entity_get(&rtxn, &keys(), target_id)
            .unwrap()
            .expect("target present");
        assert_eq!(kept_target.canonical_name.as_deref(), Some("Other Person"));
        let next_lsn = rtxn
            .open_table(NEXT_LSN_TABLE)
            .unwrap()
            .get(&())
            .unwrap()
            .expect("next_lsn advanced")
            .value();
        assert_eq!(next_lsn, 43);
    }

    #[test]
    fn entity_rename_replays_and_is_idempotent() {
        use crate::recovery::phase_bodies::{encode_entity_rename, EntityRenameBody};
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Priya Patel");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let body = encode_entity_rename(&EntityRenameBody {
            id: id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            mention: mention_body("Priya P. Patel", NOW + 30),
        });
        db.apply_entity_rename(13, NOW, &body).unwrap();
        // Re-replay: the second apply finds the tag already its own and
        // falls through to the mention write, which is idempotent on its
        // own key. No guard needed.
        db.apply_entity_rename(13, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        // A rename moves the IDENTITY TAG, which is what resolution keys
        // on. It does not move the displayed name: that is the earliest
        // surviving mention, and the rename added a later one.
        assert_eq!(
            crate::entity::ops::entity_lookup_by_name_tag(
                &rtxn,
                &keys(),
                test_scope(),
                EntityType::PERSON_ID,
                "Priya P. Patel"
            )
            .unwrap(),
            Some(id),
            "the new name is the entity's identity key"
        );
        assert_eq!(
            crate::entity::ops::entity_lookup_by_alias(
                &rtxn,
                &keys(),
                test_scope(),
                EntityType::PERSON_ID,
                "Priya Patel"
            )
            .unwrap(),
            vec![id],
            "and the displaced spelling still resolves, as an alias"
        );
        let got = entity_get(&rtxn, &keys(), id)
            .unwrap()
            .expect("entity present");
        assert_eq!(got.canonical_name.as_deref(), Some("Priya Patel"));
    }

    #[test]
    fn entity_merge_replays_and_is_idempotent() {
        use crate::recovery::phase_bodies::{encode_entity_merge, EntityMergeBody};
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Priya Patel");
        let merged = person_entity("Priya P");
        let survivor_id = survivor.id;
        let merged_id = merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &survivor,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &merged,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let body = encode_entity_merge(&EntityMergeBody {
            source: merged_id.to_bytes(),
            target: survivor_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: NOW + 100,
            confidence: 0.95,
            reason: "duplicate".into(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        });
        db.apply_entity_merge(14, NOW, &body).unwrap();
        // Re-replay: the merged_into guard skips the re-merge; no error.
        db.apply_entity_merge(14, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), merged_id)
            .unwrap()
            .expect("merged row persists");
        assert_eq!(got.merged_into, Some(survivor_id));
    }

    /// The shape that took a shard down and kept it down.
    ///
    /// merge → unmerge → tombstone, every step legal when it ran. On restart
    /// metadata already holds all three effects (each apply commits its own
    /// redb txn) while `durable_lsn` has not moved past them, so the merge
    /// record is replayed against post-tombstone state. It used to come back
    /// as `MetadataSinkError::Corruption` and fail recovery — on every boot,
    /// with no repair path.
    ///
    /// The `merged_into` guard cannot save it: after the unmerge the row is
    /// indistinguishable from one that was never merged.
    #[test]
    fn replayed_merge_survives_a_later_unmerge_and_tombstone() {
        use crate::recovery::phase_bodies::{
            encode_entity_merge, encode_entity_unmerge, EntityMergeBody, EntityUnmergeBody,
        };
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Nadia Rahman");
        let merged = person_entity("N. Rahman");
        let survivor_id = survivor.id;
        let merged_id = merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &survivor,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &merged,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let merge_body = encode_entity_merge(&EntityMergeBody {
            source: merged_id.to_bytes(),
            target: survivor_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: NOW + 100,
            confidence: 0.95,
            reason: "duplicate".into(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        });

        // The live sequence, in order.
        db.apply_entity_merge(445, NOW, &merge_body).unwrap();
        db.apply_entity_unmerge(
            446,
            NOW,
            &encode_entity_unmerge(&EntityUnmergeBody {
                merged: merged_id.to_bytes(),
                namespace_id: test_scope().namespace_id,
                space_id: test_scope().space_id_bytes,
                actor_kind: 0,
                actor_space: [0u8; 16],
                at_unix_nanos: NOW + 200,
            }),
        )
        .unwrap();
        for (lsn, id) in [(447, merged_id), (448, survivor_id)] {
            db.apply_entity_tombstone(lsn, NOW, &own_entity_tombstone(id, NOW + 300))
                .unwrap();
        }

        // Recovery replays from before the checkpoint — the merge record
        // comes round again, now against tombstoned rows.
        db.apply_entity_merge(445, NOW, &merge_body)
            .expect("a merge that no longer applies must not fail recovery");

        // Skipped, not applied: the tombstones are still the truth.
        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), merged_id)
            .unwrap()
            .expect("row persists");
        assert_eq!(
            got.merged_into, None,
            "the stale merge must not resurrect the merge link"
        );
    }

    /// A merge the write path refused is journalled too, because the WAL
    /// records intent before legality is decided. It must not fail recovery
    /// forever either.
    #[test]
    fn replayed_merge_the_write_path_refused_is_skipped() {
        use crate::recovery::phase_bodies::{encode_entity_merge, EntityMergeBody};
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let only = person_entity("Solo Entity");
        let only_id = only.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &only,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        // Merging an entity into itself is refused on the write path.
        let self_merge = encode_entity_merge(&EntityMergeBody {
            source: only_id.to_bytes(),
            target: only_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: NOW + 100,
            confidence: 0.95,
            reason: "bogus".into(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        });
        db.apply_entity_merge(500, NOW, &self_merge)
            .expect("a refused merge must not fail recovery");

        // And one whose confidence never cleared the threshold.
        let other = person_entity("Other Entity");
        let other_id = other.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &other,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let low_confidence = encode_entity_merge(&EntityMergeBody {
            source: other_id.to_bytes(),
            target: only_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            retain_aliases: true,
            retain_attributes: true,
            at_unix_nanos: NOW + 100,
            confidence: 0.1,
            reason: "too unsure".into(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        });
        db.apply_entity_merge(501, NOW, &low_confidence)
            .expect("a refused merge must not fail recovery");

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), other_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
            "a refused merge must not land on replay either"
        );
    }

    #[test]
    fn entity_unmerge_replays_and_is_idempotent() {
        use crate::recovery::phase_bodies::{
            encode_entity_merge, encode_entity_unmerge, EntityMergeBody, EntityUnmergeBody,
        };
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Priya Patel");
        let merged = person_entity("Priya P");
        let survivor_id = survivor.id;
        let merged_id = merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &survivor,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &merged,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        db.apply_entity_merge(
            14,
            NOW,
            &encode_entity_merge(&EntityMergeBody {
                source: merged_id.to_bytes(),
                target: survivor_id.to_bytes(),
                namespace_id: test_scope().namespace_id,
                space_id: test_scope().space_id_bytes,
                retain_aliases: true,
                retain_attributes: true,
                at_unix_nanos: NOW + 100,
                confidence: 0.95,
                reason: "dup".into(),
                actor_kind: 0,
                actor_space: [0u8; 16],
                grace_seconds: 7 * 24 * 60 * 60,
            }),
        )
        .unwrap();

        let body = encode_entity_unmerge(&EntityUnmergeBody {
            merged: merged_id.to_bytes(),
            namespace_id: test_scope().namespace_id,
            space_id: test_scope().space_id_bytes,
            actor_kind: 0,
            actor_space: [0u8; 16],
            at_unix_nanos: NOW + 200,
        });
        db.apply_entity_unmerge(15, NOW, &body).unwrap();
        // Re-replay: the merged_into guard skips re-unmerging; no error.
        db.apply_entity_unmerge(15, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = entity_get(&rtxn, &keys(), merged_id)
            .unwrap()
            .expect("entity restored");
        assert_eq!(got.merged_into, None);
    }

    // -----------------------------------------------------------------
    // The tenant wall on entity mutation replay.
    //
    // Update, rename, merge and unmerge each name a row by a global id, and
    // the metadata mutators rewrite whatever row carries that id. Ownership
    // is the apply layer's to enforce, so a mutation naming another tenant's
    // row is answered 404 and its record is durable all the same. Replay
    // refuses it the same way: the record carries the `(namespace, space)`
    // its write ran under, and only a row that scope owns is the record's to
    // change. Each case pairs the refused record with the owner's own, so a
    // wall that refuses everything fails as loudly as one that refuses
    // nothing.
    // -----------------------------------------------------------------

    /// The space half of the entity-update wall. A record from a sibling
    /// space inside the same namespace rewrites nothing; the owner's own
    /// update still lands.
    #[test]
    fn an_entity_update_from_another_space_leaves_the_row_unchanged() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let defended = person_entity("Defended Row");
        let updated = person_entity("Updated Row");
        let defended_id = defended.id;
        let updated_id = updated.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&defended, &updated] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_update(
                60,
                NOW,
                &entity_update_from(sibling_space_scope(), defended_id, "Taken Over", NOW + 5),
            )
        });
        outcome.expect("a cross-space update must not fail the boot");
        db.apply_entity_update(
            61,
            NOW,
            &entity_update_from(test_scope(), updated_id, "Updated By Owner", NOW + 5),
        )
        .expect("the owner may update its own entity");

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), defended_id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Defended Row"),
            "replay must not rewrite a row the record's tenant does not own",
        );
        // The owner's own update applied: it added a mention, which a
        // read renders as an alias because the earliest surviving
        // mention still supplies the displayed name.
        assert!(
            entity_get(&rtxn, &keys(), updated_id)
                .unwrap()
                .unwrap()
                .aliases
                .iter()
                .any(|a| a == "Updated By Owner"),
            "the owner's own update still applies on replay",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("60"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("refusal"),
            Some("entity belongs to another tenant"),
        );
    }

    /// The namespace half of the entity-update wall — the outer boundary. A
    /// record from another namespace rewrites nothing even when it names the
    /// same space the row lives in.
    #[test]
    fn an_entity_update_from_another_namespace_leaves_the_row_unchanged() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Defended Row");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert_eq!(
            other_namespace_scope().space_id_bytes,
            test_scope().space_id_bytes,
            "the space must match, so only the namespace can refuse this",
        );

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_update(
                62,
                NOW,
                &entity_update_from(other_namespace_scope(), id, "Taken Over", NOW + 5),
            )
        });
        outcome.expect("a cross-namespace update must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Defended Row"),
            "the namespace is the tenant wall and is never relaxed",
        );
    }

    /// No scope value is a wildcard on the update path either: a record
    /// carrying namespace 0 and the all-zero space reaches only rows those
    /// exact values own.
    #[test]
    fn an_entity_update_with_a_zero_scope_reaches_no_other_tenants_row() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Defended Row");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_update(
                63,
                NOW,
                &entity_update_from(zero, id, "Taken Over", NOW + 5),
            )
        });
        outcome.expect("a zero-scope update must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Defended Row"),
            "a default scope owns the rows it owns, and no others",
        );
    }

    /// The space half of the entity-rename wall. The owner's own rename,
    /// replayed in the same pass, still moves its canonical name.
    #[test]
    fn an_entity_rename_from_another_space_leaves_the_name_alone() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let defended = person_entity("Defended Row");
        let renamed = person_entity("Renamed Row");
        let defended_id = defended.id;
        let renamed_id = renamed.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&defended, &renamed] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_rename(
                64,
                NOW,
                &entity_rename_from(sibling_space_scope(), defended_id, "Taken Over", NOW + 5),
            )
        });
        outcome.expect("a cross-space rename must not fail the boot");
        db.apply_entity_rename(
            65,
            NOW,
            &entity_rename_from(test_scope(), renamed_id, "Renamed By Owner", NOW + 5),
        )
        .expect("the owner may rename its own entity");

        let rtxn = db.read_txn().unwrap();
        let kept = entity_get(&rtxn, &keys(), defended_id).unwrap().unwrap();
        assert_eq!(
            kept.canonical_name.as_deref(),
            Some("Defended Row"),
            "replay must not rename a row the record's tenant does not own",
        );
        assert!(
            !kept.aliases.iter().any(|a| a == "Taken Over"),
            "and must not plant the refused name in the alias trail",
        );
        // The owner's own rename applied: it moved the identity tag,
        // which is what resolution keys on.
        assert_eq!(
            crate::entity::ops::entity_lookup_by_name_tag(
                &rtxn,
                &keys(),
                test_scope(),
                EntityType::PERSON_ID,
                "Renamed By Owner"
            )
            .unwrap(),
            Some(renamed_id),
            "the owner's own rename still applies on replay",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("64"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("refusal"),
            Some("entity belongs to another tenant"),
        );
    }

    /// The namespace half of the entity-rename wall.
    #[test]
    fn an_entity_rename_from_another_namespace_leaves_the_name_alone() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Defended Row");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        assert_eq!(
            other_namespace_scope().space_id_bytes,
            test_scope().space_id_bytes,
            "the space must match, so only the namespace can refuse this",
        );

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_rename(
                66,
                NOW,
                &entity_rename_from(other_namespace_scope(), id, "Taken Over", NOW + 5),
            )
        });
        outcome.expect("a cross-namespace rename must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Defended Row"),
            "the namespace is the tenant wall and is never relaxed",
        );
    }

    /// A zero scope is not a wildcard on the rename path.
    #[test]
    fn an_entity_rename_with_a_zero_scope_reaches_no_other_tenants_row() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let e = person_entity("Defended Row");
        let id = e.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &e,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_rename(
                67,
                NOW,
                &entity_rename_from(zero, id, "Taken Over", NOW + 5),
            )
        });
        outcome.expect("a zero-scope rename must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("refusal"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Defended Row"),
            "a default scope owns the rows it owns, and no others",
        );
    }

    /// The entity-merge wall. A merge record from another namespace folds
    /// nothing, even though both endpoints share one scope and the merge
    /// would otherwise be legal. The owner's own merge, replayed in the same
    /// pass, still folds its pair.
    #[test]
    fn an_entity_merge_from_another_namespace_leaves_both_rows_independent() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Survivor Row");
        let defended = person_entity("Defended Row");
        let own_survivor = person_entity("Owner Survivor");
        let own_merged = person_entity("Owner Merged");
        let survivor_id = survivor.id;
        let defended_id = defended.id;
        let own_survivor_id = own_survivor.id;
        let own_merged_id = own_merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&survivor, &defended, &own_survivor, &own_merged] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_merge(
                70,
                NOW,
                &entity_merge_from(other_namespace_scope(), defended_id, survivor_id, NOW + 100),
            )
        });
        outcome.expect("a cross-namespace merge must not fail the boot");
        db.apply_entity_merge(
            71,
            NOW,
            &entity_merge_from(test_scope(), own_merged_id, own_survivor_id, NOW + 100),
        )
        .expect("the owner may merge its own pair");

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), defended_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
            "replay must not fold a row the record's tenant does not own",
        );
        assert_eq!(
            entity_get(&rtxn, &keys(), defended_id)
                .unwrap()
                .unwrap()
                .flags
                & flags::TOMBSTONED,
            0,
            "and must not retire it as the merge's source",
        );
        assert_eq!(
            entity_get(&rtxn, &keys(), own_merged_id)
                .unwrap()
                .unwrap()
                .merged_into,
            Some(own_survivor_id),
            "the owner's own merge still applies on replay",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("70"));
        assert_eq!(
            warning.field("merged"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("survivor"),
            Some(format!("{survivor_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("error"),
            Some("entity belongs to another tenant"),
        );
    }

    /// Both endpoints are weighed. A record whose scope owns the source but
    /// not the survivor folds nothing — the survivor is the row that would
    /// have absorbed the source's aliases, attributes, edges and statements.
    #[test]
    fn an_entity_merge_naming_another_tenants_survivor_is_skipped() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Other Space Survivor");
        let source = person_entity("Own Source");
        let survivor_id = survivor.id;
        let source_id = source.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                sibling_space_scope(),
                &survivor,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &source,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_merge(
                72,
                NOW,
                &entity_merge_from(test_scope(), source_id, survivor_id, NOW + 100),
            )
        });
        outcome.expect("a merge across the space wall must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("error"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), source_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
            "the source stays independent",
        );
    }

    /// The mirror of the case above: a record whose scope owns the survivor
    /// but not the source folds nothing, and the refusal an operator reads
    /// names the tenant wall. `merge_entity` would refuse the pair on its own
    /// intra-tenant rule, under a type-mismatch message that says nothing
    /// about ownership, so the wall is what makes the skip traceable.
    #[test]
    fn an_entity_merge_naming_another_tenants_source_is_skipped() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Own Survivor");
        let source = person_entity("Other Space Source");
        let survivor_id = survivor.id;
        let source_id = source.id;
        {
            let wtxn = db.write_txn().unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                test_scope(),
                &survivor,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            entity_put_named(
                &wtxn,
                &keys(),
                sibling_space_scope(),
                &source,
                Some(FIXTURE_SUBJECT),
                brain_core::SessionId::NONE,
                brain_core::MemoryId::from_raw(1),
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_merge(
                74,
                NOW,
                &entity_merge_from(test_scope(), source_id, survivor_id, NOW + 100),
            )
        });
        outcome.expect("a merge across the space wall must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("error"),
            Some("entity belongs to another tenant"),
            "the operator is told which rule refused the record",
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), source_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
            "the other space's row stays independent",
        );
    }

    /// A zero scope is not a wildcard on the merge path.
    #[test]
    fn an_entity_merge_with_a_zero_scope_reaches_no_other_tenants_rows() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Survivor Row");
        let merged = person_entity("Merged Row");
        let survivor_id = survivor.id;
        let merged_id = merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&survivor, &merged] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_merge(
                73,
                NOW,
                &entity_merge_from(zero, merged_id, survivor_id, NOW + 100),
            )
        });
        outcome.expect("a zero-scope merge must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("error"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), merged_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
            "a default scope owns the rows it owns, and no others",
        );
    }

    /// The entity-unmerge wall. A record from another namespace leaves the
    /// owner's merge standing; the owner's own unmerge, replayed in the same
    /// pass, still reverses its merge.
    #[test]
    fn an_entity_unmerge_from_another_namespace_leaves_the_merge_standing() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Survivor Row");
        let defended = person_entity("Defended Row");
        let own_survivor = person_entity("Owner Survivor");
        let own_merged = person_entity("Owner Merged");
        let survivor_id = survivor.id;
        let defended_id = defended.id;
        let own_survivor_id = own_survivor.id;
        let own_merged_id = own_merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&survivor, &defended, &own_survivor, &own_merged] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }
        for (lsn, source, target) in [
            (80, defended_id, survivor_id),
            (81, own_merged_id, own_survivor_id),
        ] {
            db.apply_entity_merge(
                lsn,
                NOW,
                &entity_merge_from(test_scope(), source, target, NOW + 100),
            )
            .expect("the owner's merges are legitimate");
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_unmerge(
                82,
                NOW,
                &entity_unmerge_from(other_namespace_scope(), defended_id, NOW + 200),
            )
        });
        outcome.expect("a cross-namespace unmerge must not fail the boot");
        db.apply_entity_unmerge(
            83,
            NOW,
            &entity_unmerge_from(test_scope(), own_merged_id, NOW + 200),
        )
        .expect("the owner may reverse its own merge");

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), defended_id)
                .unwrap()
                .unwrap()
                .merged_into,
            Some(survivor_id),
            "replay must not reverse a merge the record's tenant does not own",
        );
        assert_eq!(
            entity_get(&rtxn, &keys(), own_merged_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
            "the owner's own unmerge still applies on replay",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("82"));
        assert_eq!(
            warning.field("merged"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("error"),
            Some("entity belongs to another tenant"),
        );
    }

    /// A zero scope is not a wildcard on the unmerge path.
    #[test]
    fn an_entity_unmerge_with_a_zero_scope_reaches_no_other_tenants_row() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Survivor Row");
        let merged = person_entity("Merged Row");
        let survivor_id = survivor.id;
        let merged_id = merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&survivor, &merged] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }
        db.apply_entity_merge(
            84,
            NOW,
            &entity_merge_from(test_scope(), merged_id, survivor_id, NOW + 100),
        )
        .unwrap();

        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_entity_unmerge(85, NOW, &entity_unmerge_from(zero, merged_id, NOW + 200))
        });
        outcome.expect("a zero-scope unmerge must not fail the boot");
        assert_eq!(
            crate::recovery::log_capture::one_recovery_warning(&events).field("error"),
            Some("entity belongs to another tenant"),
        );

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, &keys(), merged_id)
                .unwrap()
                .unwrap()
                .merged_into,
            Some(survivor_id),
            "a default scope owns the rows it owns, and no others",
        );
    }

    /// A legitimate mutation replays silently. An operator who sees a
    /// refusal warning for a record that applied cannot tell the real
    /// refusals from the noise.
    #[test]
    fn an_owned_entity_mutation_replays_without_a_warning() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let survivor = person_entity("Survivor Row");
        let merged = person_entity("Merged Row");
        let survivor_id = survivor.id;
        let merged_id = merged.id;
        {
            let wtxn = db.write_txn().unwrap();
            for e in [&survivor, &merged] {
                entity_put_named(
                    &wtxn,
                    &keys(),
                    test_scope(),
                    e,
                    Some(FIXTURE_SUBJECT),
                    brain_core::SessionId::NONE,
                    brain_core::MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
        }

        let (outcome, events) =
            crate::recovery::log_capture::capture(|| -> Result<(), MetadataSinkError> {
                db.apply_entity_update(
                    90,
                    NOW,
                    &entity_update_from(test_scope(), survivor_id, "Survivor Updated", NOW + 5),
                )?;
                db.apply_entity_rename(
                    91,
                    NOW,
                    &entity_rename_from(test_scope(), survivor_id, "Survivor Renamed", NOW + 10),
                )?;
                db.apply_entity_merge(
                    92,
                    NOW,
                    &entity_merge_from(test_scope(), merged_id, survivor_id, NOW + 100),
                )?;
                db.apply_entity_unmerge(
                    93,
                    NOW,
                    &entity_unmerge_from(test_scope(), merged_id, NOW + 200),
                )
            });
        outcome.expect("the owner's own mutations replay");
        crate::recovery::log_capture::no_recovery_warnings(&events);

        let rtxn = db.read_txn().unwrap();
        // The rename moved the identity tag; the displayed name stays
        // with the earliest surviving mention.
        assert_eq!(
            crate::entity::ops::entity_lookup_by_name_tag(
                &rtxn,
                &keys(),
                test_scope(),
                EntityType::PERSON_ID,
                "Survivor Renamed"
            )
            .unwrap(),
            Some(survivor_id),
        );
        assert_eq!(
            entity_get(&rtxn, &keys(), merged_id)
                .unwrap()
                .unwrap()
                .merged_into,
            None,
        );
    }

    #[test]
    fn schema_update_replays_and_is_idempotent() {
        use crate::recovery::phase_bodies::{encode_schema_update, SchemaUpdateBody};
        use crate::schema::store::schema_active;
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let src = "
            namespace acme
            define entity_type Person { attributes {} }
            ";
        let body = encode_schema_update(&SchemaUpdateBody {
            namespace: "acme".into(),
            version: 1,
            space: crate::tables::scope::SPACE_BASE,
            blob: src.as_bytes().to_vec(),
            created_at_unix_nanos: NOW + 200,
            replace_all: false,
            drops: Vec::new(),
        });
        db.apply_schema_update(15, &body).unwrap();
        // Replaying the same upload preserves its schema revision.
        db.apply_schema_update(15, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
            Some(1)
        );
    }

    fn space_schema_update_body(space: [u8; 16]) -> Vec<u8> {
        use crate::recovery::phase_bodies::{encode_schema_update, SchemaUpdateBody};

        encode_schema_update(&SchemaUpdateBody {
            namespace: "acme".into(),
            version: 1,
            space,
            blob: b"namespace acme\ndefine entity_type Project { attributes {} }\n".to_vec(),
            created_at_unix_nanos: NOW,
            replace_all: false,
            drops: Vec::new(),
        })
    }

    fn space_delete_body(scope: RowScope) -> Vec<u8> {
        crate::recovery::phase_bodies::encode_space_delete(
            &crate::recovery::phase_bodies::SpaceDeleteBody {
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
            },
        )
    }

    #[test]
    fn replayed_purge_clears_a_resurrected_schema() {
        use crate::schema::store::{schema_active_exact, schema_get};
        use crate::tables::entity_type::ENTITY_TYPES_BY_SCOPE_TABLE;

        // A shard id need not be the id assigned by a tenant's local registry.
        for namespace_id in [1, 7] {
            let dir = TempDir::new().unwrap();
            let (db, _space_keys) = db_with_space_keys(&dir);
            let scope = RowScope::from_bytes(namespace_id, [0xAB; 16]);
            let decl = DeclScope::space("acme", scope.space_id_bytes);
            let create = space_create_body(scope);
            let schema = space_schema_update_body(scope.space_id_bytes);
            let delete = space_delete_body(scope);

            for _ in 0..2 {
                db.apply_space_create(1, &create).unwrap();
                db.apply_schema_update(2, &schema).unwrap();
                {
                    let rtxn = db.read_txn().unwrap();
                    assert!(schema_get(&rtxn, decl, 1).unwrap().is_some());
                    assert_eq!(
                        crate::namespace::namespace_name(
                            &rtxn,
                            brain_core::NamespaceId::from(namespace_id),
                        )
                        .unwrap()
                        .is_some(),
                        namespace_id == 1,
                    );
                }
                db.apply_space_delete(3, NOW, &delete).unwrap();

                let rtxn = db.read_txn().unwrap();
                assert!(schema_get(&rtxn, decl, 1).unwrap().is_none());
                assert_eq!(schema_active_exact(&rtxn, decl).unwrap(), None);
                assert!(rtxn
                    .open_table(ENTITY_TYPES_BY_SCOPE_TABLE)
                    .unwrap()
                    .get(&(1, scope.space_id_bytes, "Project"))
                    .unwrap()
                    .is_none());
            }
        }
    }

    #[test]
    fn absent_space_purge_clears_declarations_and_reports_them() {
        use crate::registry::keys::RefuseSpaceKeys;
        use crate::registry::space_delete_registry;
        use crate::schema::store::{schema_active_exact, schema_get};
        use crate::space::purge::{space_purge, SpacePurgeReport};

        for direct in [false, true] {
            let dir = TempDir::new().unwrap();
            let (db, _space_keys) = db_with_space_keys(&dir);
            let scope = RowScope::from_bytes(1, [0xAB; 16]);
            let decl = DeclScope::space("acme", scope.space_id_bytes);
            let schema = space_schema_update_body(scope.space_id_bytes);
            db.apply_space_create(1, &space_create_body(scope)).unwrap();
            db.apply_schema_update(2, &schema).unwrap();

            let wtxn = db.statement_write_txn().unwrap();
            let first = space_delete_registry(
                &wtxn,
                None,
                db.space_keys(),
                None,
                scope.namespace_id,
                scope.space_id_bytes,
                NOW / 1_000_000,
            )
            .unwrap();
            wtxn.commit().unwrap();
            assert!(first.existed);
            assert_eq!(first.declarations, 3);

            db.apply_schema_update(2, &schema).unwrap();
            {
                let rtxn = db.read_txn().unwrap();
                assert!(schema_get(&rtxn, decl, 1).unwrap().is_some());
            }
            let wtxn = db.statement_write_txn().unwrap();
            // This key source refuses every destruction, so declaration-only
            // cleanup must not ask it to destroy a key.
            let report = if direct {
                space_purge(
                    &wtxn,
                    None,
                    &RefuseSpaceKeys,
                    None,
                    scope.namespace_id,
                    decl,
                    NOW / 1_000_000,
                )
            } else {
                space_delete_registry(
                    &wtxn,
                    None,
                    &RefuseSpaceKeys,
                    None,
                    scope.namespace_id,
                    scope.space_id_bytes,
                    NOW / 1_000_000,
                )
            }
            .unwrap();
            wtxn.commit().unwrap();

            assert_eq!(
                report,
                SpacePurgeReport {
                    declarations: 3,
                    ..SpacePurgeReport::default()
                },
            );
            assert_ne!(report, first);
            let rtxn = db.read_txn().unwrap();
            assert!(schema_get(&rtxn, decl, 1).unwrap().is_none());
            assert_eq!(schema_active_exact(&rtxn, decl).unwrap(), None);
        }
    }

    #[test]
    fn replayed_purge_keeps_the_space_and_key_unprovisionable() {
        use crate::registry::keys::{keystore_names, SpaceKeyError, SpaceKeys as _};
        use crate::registry::{space_create, space_get, RegistryError};

        let dir = TempDir::new().unwrap();
        let (db, space_keys) = db_with_space_keys(&dir);
        let scope = RowScope::from_bytes(1, [0xAB; 16]);
        for _ in 0..2 {
            db.apply_space_create(1, &space_create_body(scope)).unwrap();
            db.apply_schema_update(2, &space_schema_update_body(scope.space_id_bytes))
                .unwrap();
            db.apply_space_delete(3, NOW, &space_delete_body(scope))
                .unwrap();
        }

        let (namespace, space) = keystore_names(scope);
        assert!(space_keys.is_destroyed(&namespace, &space));
        assert!(!space_keys.holds_space_key(&namespace, &space));
        assert!(matches!(
            space_keys.mint_space_key(&namespace, &space),
            Err(SpaceKeyError::Keystore(
                brain_crypto::KeystoreError::SpaceKeyDestroyed { .. }
            )),
        ));
        let wtxn = db.write_txn().unwrap();
        assert!(matches!(
            space_create(
                &wtxn,
                space_keys.as_ref(),
                scope.namespace_id,
                scope.space_id_bytes,
                "u:ab".into(),
                NOW,
                None,
            ),
            Err(RegistryError::SpaceKey(SpaceKeyError::Keystore(
                brain_crypto::KeystoreError::SpaceKeyDestroyed { .. }
            ))),
        ));
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(space_get(&rtxn, scope.namespace_id, scope.space_id_bytes)
            .unwrap()
            .is_none());
    }

    #[test]
    fn post_purge_schema_update_for_another_space_still_applies() {
        use crate::schema::store::{schema_active_exact, schema_get};

        for namespace_id in [1, 7] {
            let dir = TempDir::new().unwrap();
            let (db, _space_keys) = db_with_space_keys(&dir);
            let scope = RowScope::from_bytes(namespace_id, [0xAB; 16]);
            let sibling = [0xCD; 16];
            let delete = space_delete_body(scope);
            db.apply_space_create(1, &space_create_body(scope)).unwrap();
            db.apply_schema_update(2, &space_schema_update_body(scope.space_id_bytes))
                .unwrap();
            db.apply_space_delete(3, NOW, &delete).unwrap();
            db.apply_schema_update(4, &space_schema_update_body(sibling))
                .unwrap();
            db.apply_space_delete(3, NOW, &delete).unwrap();

            let rtxn = db.read_txn().unwrap();
            let sibling_decl = DeclScope::space("acme", sibling);
            assert!(schema_get(&rtxn, sibling_decl, 1).unwrap().is_some());
            assert_eq!(schema_active_exact(&rtxn, sibling_decl).unwrap(), Some(1));
            assert!(
                schema_get(&rtxn, DeclScope::space("acme", scope.space_id_bytes), 1)
                    .unwrap()
                    .is_none()
            );
        }
    }

    #[test]
    fn schema_drop_and_replace_replay_reconstruct_final_state() {
        use crate::recovery::phase_bodies::{
            encode_schema_update, SchemaDropTargetBody, SchemaUpdateBody,
        };
        use crate::schema::predicate::predicate_lookup_by_qname;
        use crate::schema::store::schema_active;
        use brain_protocol::schema::{parse_schema, SchemaItem};

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        // UPLOAD two predicates (DSL blob, additive).
        let v1_src = "\
namespace acme
define predicate likes {
    kind: Preference
    object: Value<text>
    stateful: true
}
define predicate dislikes {
    kind: Preference
    object: Value<text>
    stateful: true
}
";
        let upload = encode_schema_update(&SchemaUpdateBody {
            namespace: "acme".into(),
            version: 1,
            space: crate::tables::scope::SPACE_BASE,
            blob: v1_src.as_bytes().to_vec(),
            created_at_unix_nanos: NOW,
            replace_all: false,
            drops: Vec::new(),
        });
        db.apply_schema_update(10, &upload).unwrap();
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
                Some(1)
            );
            assert!(
                predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "likes")
                    .unwrap()
                    .is_some()
            );
            assert!(
                predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "dislikes")
                    .unwrap()
                    .is_some()
            );
        }

        // DROP predicate `likes`. The narrowed document (item removed,
        // source cleared) rides the WAL body as serde_json; the `drops` delta
        // removes the typed-graph row. This is exactly what the live handler
        // submits.
        let mut narrowed = parse_schema(v1_src).unwrap();
        narrowed
            .items
            .retain(|it| !matches!(it, SchemaItem::Predicate(p) if p.name == "likes"));
        narrowed.source = None;
        let drop_predicate = encode_schema_update(&SchemaUpdateBody {
            namespace: "acme".into(),
            version: 2,
            space: crate::tables::scope::SPACE_BASE,
            blob: serde_json::to_vec(&narrowed).unwrap(),
            created_at_unix_nanos: NOW + 1,
            replace_all: false,
            drops: vec![SchemaDropTargetBody {
                kind: brain_protocol::schema_drop_target::PREDICATE,
                name: "likes".into(),
            }],
        });
        db.apply_schema_update(11, &drop_predicate).unwrap();
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
                Some(2)
            );
            assert!(
                predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "likes")
                    .unwrap()
                    .is_none(),
                "dropped predicate must be gone after replay"
            );
            assert!(
                predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "dislikes")
                    .unwrap()
                    .is_some(),
                "sibling predicate must survive a targeted drop"
            );
        }

        // REPLACE the whole namespace (DSL blob + replace_all).
        let v3_src = "\
namespace acme
define predicate admires {
    kind: Preference
    object: Value<text>
    stateful: true
}
";
        let replace_all = encode_schema_update(&SchemaUpdateBody {
            namespace: "acme".into(),
            version: 3,
            space: crate::tables::scope::SPACE_BASE,
            blob: v3_src.as_bytes().to_vec(),
            created_at_unix_nanos: NOW + 2,
            replace_all: true,
            drops: Vec::new(),
        });
        db.apply_schema_update(12, &replace_all).unwrap();
        {
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
                Some(3)
            );
            assert!(
                predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "admires")
                    .unwrap()
                    .is_some(),
                "replacement predicate must be present"
            );
            assert!(
                predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "dislikes")
                    .unwrap()
                    .is_none(),
                "replace_all must have dropped every prior declared predicate"
            );
        }

        // Re-replay the whole sequence (crash after commit, before the LSN
        // advanced): the skip-if-(namespace,version)-exists guard makes each
        // replay a no-op, so the final state is unchanged.
        for (lsn, body) in [(10u64, &upload), (11, &drop_predicate), (12, &replace_all)] {
            db.apply_schema_update(lsn, body).unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            schema_active(&rtxn, DeclScope::base("acme")).unwrap(),
            Some(3)
        );
        assert!(
            predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "admires")
                .unwrap()
                .is_some()
        );
        assert!(
            predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "likes")
                .unwrap()
                .is_none()
        );
        assert!(
            predicate_lookup_by_qname(&rtxn, DeclScope::base("acme"), "dislikes")
                .unwrap()
                .is_none()
        );
    }

    // ----- statement create / tombstone ---------------------------------

    fn schemaless_statement(subject: EntityId) -> brain_core::Statement {
        use brain_core::{
            EvidenceRef, ExtractorId, PredicateId, StatementId, StatementKind, StatementObject,
            StatementValue, SubjectRef,
        };
        use smallvec::SmallVec;
        // PredicateId(0) is the pre-intern placeholder; recovery re-resolves
        // it from the hint, mirroring the schemaless write path.
        brain_core::Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            PredicateId::from(0),
            StatementObject::Value(StatementValue::Text("blue".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::Inline(Box::new(SmallVec::new())),
            ExtractorId::from(0),
            NOW,
            1,
        )
    }

    fn put_subject(db: &MetadataDb) -> EntityId {
        put_named_subject(db, "Subject Person")
    }

    fn put_named_subject(db: &MetadataDb, canonical: &str) -> EntityId {
        let e = person_entity(canonical);
        let id = e.id;
        let wtxn = db.write_txn().unwrap();
        crate::test_support::fixture_entity_type(&wtxn, test_scope().namespace_id, "Person");
        entity_put_named(
            &wtxn,
            &keys(),
            test_scope(),
            &e,
            Some(FIXTURE_SUBJECT),
            brain_core::SessionId::NONE,
            brain_core::MemoryId::from_raw(1),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    /// The cascade guard for `a_create_naming_a_deleted_type_is_skipped_not_fatal`.
    ///
    /// Skipping an entity create leaves later statements ABOUT that entity
    /// pointing at a subject that is now absent. `statement_create` refuses
    /// those with `UnknownSubject`, and mapped to `Corruption` that bricks the
    /// shard one record after the skip saved it — the failure moved, not
    /// removed. The same arm covers a predicate that a destructive schema
    /// phase dropped and re-interned under a new id.
    #[test]
    fn a_statement_whose_subject_is_absent_is_skipped_not_fatal() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::statement::statement_get;
        use crate::tables::statement::metadata_from_statement;

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        // A subject that was never written — exactly the state an upstream
        // entity skip leaves behind.
        let absent = brain_core::EntityId::new();
        let s = schemaless_statement(absent);
        let sid = s.id;

        let body = encode_statement_create(&StatementCreateBody {
            meta: metadata_from_statement(&s, test_scope()),
            predicate_intern_hint: Some(("app".into(), "knows".into())),
            evidence_overflow: Vec::new(),
        });
        db.apply_statement_create(182, NOW, &body)
            .expect("a statement about a skipped subject must be skipped, not abort the shard");

        let rtxn = db.read_txn().unwrap();
        assert!(
            statement_get(&rtxn, sid).unwrap().is_none(),
            "the statement must NOT be materialised without its subject",
        );
    }

    #[test]
    fn statement_create_schemaless_replays_interns_and_is_idempotent() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::statement::statement_get;
        use crate::tables::statement::{
            metadata_from_statement, statement_flags, OpenStatementRows,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let subject = put_subject(&db);
        let s = schemaless_statement(subject);
        let sid = s.id;

        let body = encode_statement_create(&StatementCreateBody {
            meta: metadata_from_statement(&s, test_scope()),
            predicate_intern_hint: Some(("app".into(), "knows".into())),
            evidence_overflow: Vec::new(),
        });
        db.apply_statement_create(20, NOW, &body).unwrap();
        // Re-replay must be idempotent (skip-if-present), not error.
        db.apply_statement_create(20, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = statement_get(&rtxn, sid)
            .unwrap()
            .expect("statement present");
        // Predicate was re-interned away from the PredicateId(0) placeholder.
        assert_ne!(got.predicate, brain_core::PredicateId::from(0));
        // IMPLICIT_PREDICATE was stamped (schemaless write).
        let t = rtxn.open_statement_rows().unwrap();
        let row = t.get(&sid.to_bytes()).unwrap().map(|g| g.value()).unwrap();
        assert!(row.flags & statement_flags::IMPLICIT_PREDICATE != 0);
    }

    #[test]
    fn replay_maintains_new_statement_and_entity_indexes() {
        // Coverage guard: WAL replay of an EntityCreate + StatementCreate
        // into a FRESH redb (the apply_* path, NOT backfill-on-open) must
        // maintain the additive id-ordered / by-type indexes exactly as the
        // live CRUD path does. Backfill only covers pre-index DBs; the replay
        // apply path is what re-populates them after a crash, so it must write
        // these indexes itself.
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::statement::statement_get;
        use crate::tables::entity::ENTITY_BY_TYPE_TABLE;
        use crate::tables::statement::{
            metadata_from_statement, STATEMENTS_BY_PREDICATE_ID_TABLE,
            STATEMENTS_BY_SUBJECT_ID_TABLE,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let scope = test_scope();

        // 1. Replay the subject entity via the create apply path (not entity_put).
        let subject_entity = person_entity("Replay Subject");
        let subject_id = subject_entity.id;
        let entity_body = create_body(&subject_entity, scope);
        db.apply_entity_create(30, NOW, &entity_body).unwrap();

        // 2. Replay a schemaless statement about that subject.
        let s = schemaless_statement(subject_id);
        let sid = s.id;
        let stmt_body = encode_statement_create(&StatementCreateBody {
            meta: metadata_from_statement(&s, scope),
            predicate_intern_hint: Some(("app".into(), "knows".into())),
            evidence_overflow: Vec::new(),
        });
        db.apply_statement_create(31, NOW, &stmt_body).unwrap();

        let rtxn = db.read_txn().unwrap();

        // The replayed statement's predicate was interned away from the
        // PredicateId(0) placeholder; read it back to key the predicate index.
        let got = statement_get(&rtxn, sid)
            .unwrap()
            .expect("statement present");
        let predicate_id = got.predicate.raw();

        // by_subject_id index row for the replayed statement.
        let bysi = rtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE).unwrap();
        assert!(
            bysi.get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                subject_id.to_bytes(),
                sid.to_bytes(),
            ))
            .unwrap()
            .is_some(),
            "replay must write STATEMENTS_BY_SUBJECT_ID_TABLE"
        );

        // by_predicate_id index row for the replayed statement.
        let bypi = rtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE).unwrap();
        assert!(
            bypi.get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                predicate_id,
                sid.to_bytes(),
            ))
            .unwrap()
            .is_some(),
            "replay must write STATEMENTS_BY_PREDICATE_ID_TABLE"
        );

        // by-(scope, type) listing index row for the replayed entity.
        let byt = rtxn.open_table(ENTITY_BY_TYPE_TABLE).unwrap();
        assert!(
            byt.get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                EntityType::PERSON_ID.raw(),
                subject_id.to_bytes(),
            ))
            .unwrap()
            .is_some(),
            "replay must write ENTITY_BY_TYPE_TABLE"
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn subject_postings_match_recount_after_restart() {
        use crate::entity::subject_names::{
            subject_name_tag, SUBJECT_NAMES_BY_ENTITY_TABLE, SUBJECT_NAMES_TABLE,
        };
        use crate::recovery::memory::cascade_space_forget;
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::statement::statement_create;
        use crate::tables::entity::ENTITIES_TABLE;
        use crate::tables::entity_mention::AttributeIntent;
        use crate::tables::memory::MEMORIES_TABLE;
        use crate::tables::statement::STATEMENTS_BY_SUBJECT_ID_TABLE;
        use crate::tables::statement::{metadata_from_statement, OpenStatementRows};
        use brain_core::{
            EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, RequestId, SessionId, SourceGroup,
        };
        use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
        use std::collections::BTreeSet;

        let scope = test_scope();
        let keys = keys();
        let survivor = person_entity("Replay Survivor");
        let merged = person_entity("Replay Duplicate");
        let alias = "Replay Alias";
        let kept_memory = MemoryId::pack(scope.namespace_id, 2, 1);
        let forgotten_memory = MemoryId::pack(scope.namespace_id, 3, 1);
        let statement = |memory_id| {
            let mut statement = schemaless_statement(merged.id);
            statement.evidence =
                EvidenceRef::Inline(Box::new(smallvec::smallvec![EvidenceEntry {
                    memory_id,
                    source_group: SourceGroup::from_group_id(1),
                    confidence_milli: 900,
                    timestamp_unix_nanos: NOW,
                    extractor_id: ExtractorId::from(0),
                }]));
            statement
        };
        let kept = statement(kept_memory);
        let forgotten = statement(forgotten_memory);
        let registered = fresh_db;
        let seed_sources = |db: &MetadataDb| {
            let txn = db.write_txn().unwrap();
            for id in [kept_memory, forgotten_memory] {
                crate::test_support::write_memory(&txn, scope, id).unwrap();
                // Replay authors each fact's citation over its source text.
                crate::test_support::write_memory_text(&txn, id, "Replay Duplicate likes blue.");
            }
            txn.commit().unwrap();
        };
        let forget = |db: &MetadataDb| {
            let txn = db.statement_write_txn().unwrap();
            let payload = ForgetPayload {
                memory_id: forgotten_memory,
                request_id: RequestId::from([9; 16]),
                space_id: scope.space(),
                namespace_id: scope.namespace(),
                mode: ForgetMode::Hard,
                reason: ForgetReason::ClientRequest,
            };
            let prior = db
                .forget_memory_in_txn(&txn, 16, NOW + 3, &payload)
                .unwrap();
            let history = cascade_space_forget(
                &txn,
                &payload,
                16,
                prior,
                NOW + 3,
                crate::cascade::ForgetGrace::DEFAULT,
            )
            .unwrap();
            for (memory, events) in history {
                crate::space_history::append_history(
                    &txn,
                    memory,
                    NOW + 3,
                    16,
                    &events,
                    txn.history_retention(),
                )
                .unwrap();
            }
            txn.commit().unwrap();
        };
        let check = |db: &MetadataDb| {
            let read = db.read_txn().unwrap();
            let memories = read.open_table(MEMORIES_TABLE).unwrap();
            assert!(memories
                .get(forgotten_memory.to_be_bytes())
                .unwrap()
                .unwrap()
                .value()
                .is_hard_forgotten());
            assert!(memories
                .get(kept_memory.to_be_bytes())
                .unwrap()
                .unwrap()
                .value()
                .is_active());
            let kept_row = read
                .open_statement_rows()
                .unwrap()
                .get(kept.id.to_bytes())
                .unwrap()
                .unwrap()
                .value();
            assert_eq!(kept_row.subject_entity_bytes, survivor.id.to_bytes());
            let postings = BTreeSet::from([(
                (
                    scope.namespace_id,
                    scope.space_id_bytes,
                    survivor.id.to_bytes(),
                    kept.id.to_bytes(),
                ),
                kept_memory.to_be_bytes(),
            )]);
            let rows = read.open_statement_rows().unwrap();
            let actual_postings = read
                .open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .filter_map(|entry| {
                    let (key, _) = entry.unwrap();
                    let key = key.value();
                    let row = rows.get(key.3).unwrap().unwrap().value();
                    let source = row.evidence_inline.first()?.memory_id_bytes;
                    memories
                        .get(source)
                        .unwrap()
                        .filter(|memory| memory.value().is_active())
                        .map(|_| (key, source))
                })
                .collect::<BTreeSet<_>>();
            assert_eq!(
                actual_postings, postings,
                "postings differ from surviving evidence"
            );

            let mut names = BTreeSet::new();
            for entry in read.open_table(ENTITIES_TABLE).unwrap().iter().unwrap() {
                let (key, row) = entry.unwrap();
                let row_scope = row.value().scope();
                let id = key.value();
                let entity = entity_get(&read, &keys, EntityId::from(id))
                    .unwrap()
                    .unwrap();
                for spelling in entity.canonical_name.iter().chain(&entity.aliases) {
                    let tag = subject_name_tag(&keys, crate::TagGeneration::FIRST, spelling)
                        .unwrap()
                        .unwrap();
                    names.insert((row_scope.namespace_id, row_scope.space_id_bytes, tag, id));
                }
            }
            assert_eq!(names.len(), 3);
            let reverse = names
                .iter()
                .map(|&(ns, space, tag, id)| (ns, space, id, tag))
                .collect::<BTreeSet<_>>();
            let actual_names = read
                .open_table(SUBJECT_NAMES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect::<BTreeSet<_>>();
            let actual_reverse = read
                .open_table(SUBJECT_NAMES_BY_ENTITY_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect::<BTreeSet<_>>();
            assert_eq!(
                actual_names, names,
                "forward names differ from entity recount"
            );
            assert_eq!(
                actual_reverse, reverse,
                "reverse names differ from entity recount"
            );
            (actual_postings, actual_names, actual_reverse)
        };

        let live_dir = TempDir::new().unwrap();
        {
            let live = registered(&live_dir);
            seed_sources(&live);
            let txn = live.statement_write_txn().unwrap();
            for entity in [&survivor, &merged] {
                entity_put_named(
                    &txn,
                    &keys,
                    scope,
                    entity,
                    Some(FIXTURE_SUBJECT),
                    SessionId::NONE,
                    MemoryId::from_raw(1),
                    NOW,
                )
                .unwrap();
            }
            super::entity_rename(
                &txn,
                &keys,
                merged.id,
                &mention_body(alias, NOW + 1).to_mention(AttributeIntent::Unchanged),
            )
            .unwrap();
            for (name, statement) in [("kept", &kept), ("forgotten", &forgotten)] {
                let mut statement = statement.clone();
                statement.predicate = super::predicate_intern_or_get(
                    &txn,
                    DeclScope::space("app", scope.space_id_bytes),
                    name,
                    0,
                    NOW,
                )
                .unwrap();
                assert_eq!(
                    statement_create(&txn, scope, SessionId::NONE, &statement, NOW).unwrap(),
                    statement.id
                );
            }
            super::merge_entity(
                &txn,
                survivor.id,
                merged.id,
                0.95,
                "duplicate".into(),
                super::MergeActor::System,
                crate::entity::merge::MergeAuthority::Reviewer,
                7 * 24 * 60 * 60,
                NOW + 2,
            )
            .unwrap();
            txn.commit().unwrap();
            forget(&live);
        }
        let live = registered(&live_dir);
        let expected = check(&live);

        let replay_dir = TempDir::new().unwrap();
        let replay = registered(&replay_dir);
        seed_sources(&replay);
        let replay_all = || {
            replay
                .apply_entity_create(10, NOW, &create_body(&survivor, scope))
                .unwrap();
            replay
                .apply_entity_create(11, NOW, &create_body(&merged, scope))
                .unwrap();
            replay
                .apply_entity_rename(
                    12,
                    NOW,
                    &entity_rename_from(scope, merged.id, alias, NOW + 1),
                )
                .unwrap();
            for (lsn, name, statement) in [(13, "kept", &kept), (14, "forgotten", &forgotten)] {
                let body = encode_statement_create(&StatementCreateBody {
                    meta: metadata_from_statement(statement, scope),
                    predicate_intern_hint: Some(("app".into(), name.into())),
                    evidence_overflow: Vec::new(),
                });
                replay.apply_statement_create(lsn, NOW, &body).unwrap();
            }
            replay
                .apply_entity_merge(
                    15,
                    NOW,
                    &entity_merge_from(scope, merged.id, survivor.id, NOW + 2),
                )
                .unwrap();
            forget(&replay);
        };
        replay_all();
        assert_eq!(check(&replay), expected);
        replay_all();
        assert_eq!(check(&replay), expected);
    }

    #[test]
    fn replayed_statement_is_reachable_by_a_session_scoped_read() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::statement::list::{
            statement_list_in_session, StatementListFilter, StatementPageExtra,
        };
        use crate::statement::statement_get;
        use crate::tables::statement::metadata_from_statement;
        use brain_core::SessionId;

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let scope = test_scope();

        let subject_entity = person_entity("Session Replay Subject");
        let subject_id = subject_entity.id;
        let entity_body = create_body(&subject_entity, scope);
        db.apply_entity_create(40, NOW, &entity_body).unwrap();

        let source_text = "Session Replay Subject likes blue.";
        let source = brain_core::MemoryId::pack(scope.namespace_id, 41, 1);
        let txn = FixtureGraphWrite::begin(&db, scope, NOW);
        crate::test_support::write_memory(&txn, scope, source).unwrap();
        crate::test_support::write_memory_text(&txn, source, source_text);
        txn.track_memory(source);
        txn.publish();

        let mut s = schemaless_statement(subject_id);
        s.evidence =
            brain_core::EvidenceRef::inline_from_slice(&[brain_core::EvidenceEntry::from_parts(
                source,
                brain_core::SourceGroup::from_group_id(1),
                0.9,
                NOW,
                brain_core::ExtractorId::from(0),
            )]);
        let sid = s.id;
        let mut meta = metadata_from_statement(&s, scope);
        meta.session_id = 31;
        let stmt_body = encode_statement_create(&StatementCreateBody {
            meta,
            predicate_intern_hint: Some(("app".into(), "knows".into())),
            evidence_overflow: Vec::new(),
        });
        let at = crate::test_support::next_wal_position(&db, scope).raw();
        db.apply_statement_create(at, NOW, &stmt_body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let filter = StatementListFilter::default();
        let extra = StatementPageExtra::default();
        let session_rows =
            statement_list_in_session(&rtxn, scope, SessionId::from(31), &filter, &extra).unwrap();
        assert_eq!(
            session_rows.iter().map(|row| row.id).collect::<Vec<_>>(),
            vec![sid]
        );
        assert!(
            statement_list_in_session(&rtxn, scope, SessionId::NONE, &filter, &extra)
                .unwrap()
                .is_empty()
        );
        assert!(statement_get(&rtxn, sid).unwrap().is_some());
    }

    #[test]
    fn replay_preserves_the_original_record_stamp() {
        use super::StatementWriteTransaction;
        use crate::recovery::phase_bodies::{
            encode_statement_create, encode_statement_retier, StatementCreateBody,
            StatementRetierBody,
        };
        use crate::statement::resolve::tier_to_byte;
        use crate::tables::statement::{
            metadata_from_statement, tombstone_reason, OpenStatementRows,
        };
        use brain_core::TrustTier;
        use brain_storage::{
            recovery::MetadataSink,
            wal::{
                kinds::WalRecordKind,
                payload::{PhaseBodyRecord, WalPayload},
            },
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let scope = test_scope();
        let claim = schemaless_statement(put_subject(&db));
        let phase =
            |kind, body| WalPayload::PhaseBody(PhaseBodyRecord::new(kind, scope.space(), body));
        let create = phase(
            WalRecordKind::StatementCreate,
            encode_statement_create(&StatementCreateBody {
                meta: metadata_from_statement(&claim, scope),
                predicate_intern_hint: Some(("app".into(), "property".into())),
                evidence_overflow: Vec::new(),
            }),
        );
        let retier = |tier| {
            phase(
                WalRecordKind::StatementRetier,
                encode_statement_retier(&StatementRetierBody {
                    namespace_id: scope.namespace_id,
                    space_id: scope.space_id_bytes,
                    id: claim.id.to_bytes(),
                    new_tier: tier_to_byte(tier),
                    at_unix_nanos: NOW + 2,
                }),
            )
        };
        let frontier = |db: &MetadataDb, scope| {
            StatementWriteTransaction::published_record(&db.read_txn().unwrap(), scope).unwrap()
        };
        db.apply(20, NOW + 10, &create).unwrap();
        assert_eq!(
            frontier(&db, scope),
            Some((NOW + 10, 20, 0)),
            "publication uses the prepared frame clock"
        );
        let first = retier(TrustTier::Asserted);
        db.apply(21, NOW + 11, &first).unwrap();
        db.apply(22, NOW + 9, &retier(TrustTier::Reported)).unwrap();
        drop(db);

        let db = fresh_db(&dir);
        db.apply(21, NOW + 100, &first).unwrap();
        let snapshot = db.read_txn().unwrap();
        let table = snapshot.open_statement_rows().unwrap();
        assert_eq!(
            table
                .get(claim.id.to_bytes())
                .unwrap()
                .unwrap()
                .value()
                .tier,
            tier_to_byte(TrustTier::Reported),
        );
        assert_eq!(frontier(&db, scope), Some((NOW + 11, 22, 0)));
        drop(table);
        drop(snapshot);

        let retire = |issuer, id| {
            phase(
                WalRecordKind::StatementTombstone,
                statement_tombstone_from(issuer, id, tombstone_reason::USER_REQUEST, NOW + 4),
            )
        };
        db.apply(23, NOW + 101, &retire(sibling_space_scope(), claim.id))
            .unwrap();
        db.apply(
            24,
            NOW + 102,
            &retire(scope, brain_core::StatementId::new()),
        )
        .unwrap();
        assert_eq!(frontier(&db, sibling_space_scope()), None);
        assert_eq!(frontier(&db, scope), Some((NOW + 11, 22, 0)));

        let retire = retire(scope, claim.id);
        db.apply(25, NOW + 8, &retire).unwrap();
        db.apply(25, NOW + 103, &retire).unwrap();
        assert_eq!(frontier(&db, scope), Some((NOW + 11, 25, 0)));
        let snapshot = db.read_txn().unwrap();
        let table = snapshot.open_statement_rows().unwrap();
        let retired = table.get(claim.id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(retired.tombstoned_at_unix_nanos, Some(NOW + 4));
    }

    #[test]
    fn statement_tombstone_replays_and_is_idempotent() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::tables::statement::{
            metadata_from_statement, tombstone_reason, OpenStatementRows,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let subject = put_subject(&db);
        let s = schemaless_statement(subject);
        let sid = s.id;
        let create = encode_statement_create(&StatementCreateBody {
            meta: metadata_from_statement(&s, test_scope()),
            predicate_intern_hint: Some(("app".into(), "knows".into())),
            evidence_overflow: Vec::new(),
        });
        db.apply_statement_create(20, NOW, &create).unwrap();

        let body = own_statement_tombstone(sid, tombstone_reason::USER_REQUEST, NOW + 5);
        db.apply_statement_tombstone(21, NOW, &body).unwrap();
        // Re-replay: statement_tombstone short-circuits on an already-
        // tombstoned row, so this is a no-op.
        db.apply_statement_tombstone(21, NOW, &body).unwrap();

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_statement_rows().unwrap();
        let row = t.get(&sid.to_bytes()).unwrap().map(|g| g.value()).unwrap();
        assert!(row.is_tombstoned());
        assert_eq!(row.is_current, 0);
    }

    /// A statement the write path refused on a predicate's `kind_constraint`
    /// must be skipped on replay, not treated as corruption.
    ///
    /// Observed, not hypothesised: a client asserted a `Fact` against a
    /// predicate declared `Preference`. The write reached the WAL before the
    /// metadata apply rejected it, the caller got an error, and the record
    /// stayed on disk — so the next boot met the same refusal during
    /// recovery, mapped it to `Corruption`, and the shard never started
    /// again. One refused client write permanently bricked the server.
    ///
    /// The create arm named three skippable errors explicitly while its
    /// siblings already delegated to `statement_rejection_is_replayable`,
    /// which classifies this rejection as replayable. The arm now uses it.
    #[test]
    fn replayed_statement_create_the_write_path_refused_is_skipped() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::schema::predicate::predicate_intern_with_subject;
        use crate::tables::statement::{metadata_from_statement, OpenStatementRows};
        use brain_core::StatementKind;

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let subject = put_subject(&db);

        // A predicate that only accepts Preference statements.
        let pid = {
            let wtxn = db.write_txn().unwrap();
            let id = predicate_intern_with_subject(
                &wtxn,
                DeclScope::base("app"),
                "tone",
                Some(StatementKind::Preference),
                crate::schema::predicate::ObjectConstraint::default(),
                0,
                1,
                "only a Preference may use this predicate",
                true,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
            id
        };

        // `schemaless_statement` is a Fact, so this create violates the
        // constraint exactly as the observed write did.
        let mut s = schemaless_statement(subject);
        s.predicate = pid;
        let record = encode_statement_create(&StatementCreateBody {
            meta: metadata_from_statement(&s, test_scope()),
            predicate_intern_hint: None,
            evidence_overflow: Vec::new(),
        });

        db.apply_statement_create(40, NOW, &record)
            .expect("a create the write path refused must not fail recovery");

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_statement_rows().unwrap();
        assert!(
            t.get(&s.id.to_bytes()).unwrap().is_none(),
            "the skip must not write the refused statement"
        );
    }

    /// A retracted statement's row is physically reclaimed, so the record
    /// that retired it outlives the row it names.
    ///
    /// Same shape as the merge case, reached by an ordinary route: retract
    /// is the documented way to destroy a claim's content, the reclaim
    /// sweep removes the row, and the tombstone record then replays into
    /// `NotFound`. As corruption that is an unbootable shard; the sweep
    /// itself already treats a missing row as merely skipped.
    #[test]
    fn replayed_statement_tombstone_survives_the_row_being_reclaimed() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::tables::statement::{
            metadata_from_statement, tombstone_reason, OpenStatementRows,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let subject = put_subject(&db);
        let s = schemaless_statement(subject);
        let sid = s.id;
        db.apply_statement_create(
            30,
            NOW,
            &encode_statement_create(&StatementCreateBody {
                meta: metadata_from_statement(&s, test_scope()),
                predicate_intern_hint: Some(("app".into(), "knows".into())),
                evidence_overflow: Vec::new(),
            }),
        )
        .unwrap();

        let retire = own_statement_tombstone(sid, tombstone_reason::RETRACT, NOW + 5);
        db.apply_statement_tombstone(31, NOW, &retire).unwrap();

        // The reclaim sweep removes a retracted row outright.
        {
            let wtxn = db.statement_write_txn().unwrap();
            {
                let mut t = wtxn.open_statement_rows_mut().unwrap();
                t.remove_graph_row(&sid.to_bytes()).unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Recovery replays the retire record against a row that is gone.
        db.apply_statement_tombstone(31, NOW, &retire)
            .expect("a tombstone whose row was reclaimed must not fail recovery");

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_statement_rows().unwrap();
        assert!(
            t.get(&sid.to_bytes()).unwrap().is_none(),
            "the skip must not resurrect the reclaimed row"
        );
    }

    /// The tenant wall on a statement tombstone replay. A record naming a row
    /// another space owns retires nothing and the row stays current; the
    /// owner's own record, replayed in the same pass, still retires its row.
    /// One warning names the LSN, the statement id and the refusal.
    #[test]
    fn a_statement_tombstone_from_a_sibling_space_is_skipped_and_the_owners_applies() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::tables::statement::{
            metadata_from_statement, tombstone_reason, OpenStatementRows,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        let defended = schemaless_statement(put_named_subject(&db, "Defended Subject"));
        let retired = schemaless_statement(put_named_subject(&db, "Retired Subject"));
        let (defended_id, retired_id) = (defended.id, retired.id);
        for (lsn, s) in [(20u64, &defended), (21, &retired)] {
            db.apply_statement_create(
                lsn,
                NOW,
                &encode_statement_create(&StatementCreateBody {
                    meta: metadata_from_statement(s, test_scope()),
                    predicate_intern_hint: Some(("app".into(), "knows".into())),
                    evidence_overflow: Vec::new(),
                }),
            )
            .unwrap();
        }

        let (outcome, events) = crate::recovery::log_capture::capture(|| {
            db.apply_statement_tombstone(
                30,
                NOW,
                &statement_tombstone_from(
                    sibling_space_scope(),
                    defended_id,
                    tombstone_reason::USER_REQUEST,
                    NOW + 5,
                ),
            )?;
            db.apply_statement_tombstone(
                31,
                NOW,
                &own_statement_tombstone(retired_id, tombstone_reason::USER_REQUEST, NOW + 6),
            )
        });
        outcome.expect("a cross-tenant tombstone must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_statement_rows().unwrap();
        let defended_row = t
            .get(&defended_id.to_bytes())
            .unwrap()
            .map(|g| g.value())
            .expect("the owner's row survives");
        assert!(
            !defended_row.is_tombstoned(),
            "replay must not retire a row the record's tenant does not own",
        );
        assert_eq!(defended_row.is_current, 1);
        assert!(
            t.get(&retired_id.to_bytes())
                .unwrap()
                .map(|g| g.value())
                .expect("a tombstoned statement keeps its row")
                .is_tombstoned(),
            "the owner's own tombstone still applies",
        );

        let warning = crate::recovery::log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("30"));
        assert_eq!(
            warning.field("statement"),
            Some(format!("{defended_id:?}")).as_deref()
        );
        assert_eq!(
            warning.field("error"),
            Some("statement belongs to another tenant"),
        );
    }

    /// The namespace half of the statement wall, and that no scope value is a
    /// wildcard: a record from another namespace at the row's own space, and
    /// one carrying the system namespace with the all-zero space, both retire
    /// nothing.
    #[test]
    fn a_statement_tombstone_from_another_namespace_or_a_zero_scope_is_skipped() {
        use crate::recovery::phase_bodies::{encode_statement_create, StatementCreateBody};
        use crate::tables::statement::{
            metadata_from_statement, tombstone_reason, OpenStatementRows,
        };

        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let s = schemaless_statement(put_subject(&db));
        let sid = s.id;
        db.apply_statement_create(
            20,
            NOW,
            &encode_statement_create(&StatementCreateBody {
                meta: metadata_from_statement(&s, test_scope()),
                predicate_intern_hint: Some(("app".into(), "knows".into())),
                evidence_overflow: Vec::new(),
            }),
        )
        .unwrap();

        assert_eq!(
            other_namespace_scope().space_id_bytes,
            test_scope().space_id_bytes,
            "the space must match, so only the namespace can refuse this",
        );
        let zero = RowScope::from_bytes(0, crate::tables::scope::SPACE_BASE);
        for (lsn, issuer) in [(40u64, other_namespace_scope()), (41, zero)] {
            let (outcome, events) = crate::recovery::log_capture::capture(|| {
                db.apply_statement_tombstone(
                    lsn,
                    NOW,
                    &statement_tombstone_from(issuer, sid, tombstone_reason::USER_REQUEST, NOW + 5),
                )
            });
            outcome.expect("a cross-tenant tombstone must not fail the boot");
            assert_eq!(
                crate::recovery::log_capture::one_recovery_warning(&events).field("error"),
                Some("statement belongs to another tenant"),
            );
        }

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_statement_rows().unwrap();
        assert!(
            !t.get(&sid.to_bytes())
                .unwrap()
                .map(|g| g.value())
                .unwrap()
                .is_tombstoned(),
            "neither another namespace nor a default scope owns this row",
        );
    }

    /// The fail-stop half of the statement contract, the sibling of the entity
    /// and relation cases: a storage, table, decode or nested-op fault is the
    /// substrate being wrong, not the request, and must keep aborting
    /// recovery. Stable request refusals stay skips.
    #[test]
    fn statement_storage_faults_are_fail_stop_and_refusals_are_skips() {
        use super::{statement_rejection_is_replayable, StatementOpError};
        use crate::schema::predicate::PredicateOpError;
        use brain_core::StatementId;

        for substrate in [
            StatementOpError::Storage(redb::StorageError::Corrupted("page".into())),
            StatementOpError::Table(redb::TableError::TableDoesNotExist("statements".into())),
            StatementOpError::Kind(crate::schema::kind::KindOpError::Conflict("tone".into())),
            StatementOpError::DecodeFailed,
            StatementOpError::PredicateOp(PredicateOpError::Dependency("namespace".into())),
            StatementOpError::EntityOp(EntityOpError::MergeRedirectCycle(EntityId::new())),
        ] {
            assert!(
                !statement_rejection_is_replayable(&substrate),
                "{substrate} is damage an operator repairs, not a refused request",
            );
        }
        for refusal in [
            StatementOpError::NotFound(StatementId::new()),
            StatementOpError::AlreadyExists(StatementId::new()),
            StatementOpError::AlreadyTombstoned(StatementId::new()),
            StatementOpError::AlreadySuperseded(StatementId::new(), StatementId::new()),
            StatementOpError::UnknownPredicate(7),
            StatementOpError::UnknownSubject(EntityId::new()),
            StatementOpError::UnknownObjectEntity(EntityId::new()),
            StatementOpError::EventCannotSupersede,
            StatementOpError::SubjectMismatch,
            StatementOpError::PredicateMismatch,
            StatementOpError::InvalidArgument("confidence out of range"),
        ] {
            assert!(
                statement_rejection_is_replayable(&refusal),
                "{refusal} is a refusal the write path hands its caller",
            );
        }
    }

    #[test]
    fn unknown_evidence_memory_is_not_a_replayable_rejection() {
        let memory = brain_core::MemoryId::from_raw(41);
        assert!(!super::statement_rejection_is_replayable(
            &super::StatementOpError::UnknownEvidenceMemory(memory),
        ));
    }
}
