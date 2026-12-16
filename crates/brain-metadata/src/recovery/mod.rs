//! `impl MetadataSink for MetadataDb`.
//!
//! Translates `WalPayload` variants into redb table writes,
//! one variant per `apply_*` helper. Recovery feeds records in LSN
//! order; the sink commits each `apply` call as its own redb write
//! transaction.
//!
//! ## Module layout
//!
//! Per-variant apply helpers live in family modules. The
//! [`MetadataSink`] impl below dispatches each `WalPayload` variant
//! into the appropriate family function. The `edge`, `relation` and
//! `phases` families implement a private replay trait declared here, so
//! their apply paths are reachable only through this dispatch.
//!
//! - [`memory`] — Encode / UpdateKind / UpdateSession
//! - `edge` — Link / Unlink
//! - [`relation`] — RelationLink / RelationSupersede / RelationTombstone
//! - `phases` — `PhaseBody(_)`: entity, statement, schema, space and
//!   session phases, dispatched on the record kind
//! - [`reclaim`] — Reclaim
//! - [`checkpoint`] — CheckpointBegin (inlined here as in-memory) / CheckpointEnd
//! - [`currency`] — the stored half of §6c's retroactive invalidation and
//!   `re-tier`, shared by the live apply path and the replay arms
//!
//! `TxnBegin` / `TxnCommit` / `TxnAbort` are dispatched inline in the
//! match arm below — they have no family module because the sink's only
//! job for them is to advance `next_lsn` (see the comment at the match arm).
//!
//! ## Fields replay cannot fill
//!
//! - `MemoryMetadata.edges_out_count` / `edges_in_count` aren't
//!   maintained on Link/Unlink. The CounterReconcileWorker recomputes
//!   them against the edge tables.

use brain_core::EdgeKind;
use brain_storage::recovery::{MetadataSink, MetadataSinkError};
use brain_storage::wal::payload::{
    EdgePayload, EncodePayload, LinkPayload, PhaseBodyRecord, RelationLinkPayload,
    RelationSupersedePayload, RelationTombstonePayload, UnlinkPayload, UpdateKindPayload,
    UpdateSessionPayload, WalPayload,
};
use redb::{ReadableTable, WriteTransaction};

use crate::checkpoint_progress::CheckpointState;
use crate::db::MetadataDb;
use crate::tables::edge::{derived_by, EdgeData, EdgeKey};
use crate::tables::next_lsn::NEXT_LSN_TABLE;
use crate::tables::scope::RowScope;

pub mod checkpoint;
pub mod currency;
mod edge;
pub mod memory;
#[cfg(target_os = "linux")]
pub use memory::purge_source_derivation;
pub mod phase_bodies;
mod phases;
pub mod reclaim;
pub mod relation;

// ---------------------------------------------------------------------------
// MetadataSink trait impl — single dispatch entry point for recovery.
// ---------------------------------------------------------------------------

impl MetadataSink for MetadataDb {
    fn durable_lsn(&self) -> u64 {
        self.checkpoints().durable_lsn()
    }

    fn apply(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        payload: &WalPayload,
    ) -> Result<(), MetadataSinkError> {
        match payload {
            WalPayload::Encode(p) => self.apply_encode(lsn, timestamp_ns, p),
            WalPayload::Link(p) => self.apply_link(lsn, timestamp_ns, p),
            WalPayload::Unlink(p) => self.apply_unlink(lsn, timestamp_ns, p),
            WalPayload::Reclaim(p) => self.apply_reclaim(lsn, p),
            WalPayload::UpdateKind(p) => self.apply_update_kind(lsn, timestamp_ns, p),
            WalPayload::UpdateSession(p) => self.apply_update_session(lsn, timestamp_ns, p),
            WalPayload::CheckpointBegin(p) => {
                self.bump_next_lsn(lsn)?;
                self.note_checkpoint_begin(p.checkpoint_id, p.started_at_unix_nanos);
                Ok(())
            }
            WalPayload::CheckpointEnd(p) => self.record_checkpoint_end(lsn, timestamp_ns, p),
            WalPayload::TxnBegin(_) | WalPayload::TxnCommit(_) | WalPayload::TxnAbort(_) => {
                // Txn brackets are no-ops at this sink. The recovery
                // driver (brain_storage::recovery::recover) already
                // buffers records between a matching Begin/Commit pair
                // and only invokes apply() on the committed members;
                // aborted transactions never reach the sink. The sink's
                // only remaining duty for a bracket record is keeping
                // the next_lsn watermark monotonic.
                self.bump_next_lsn(lsn)
            }
            WalPayload::PhaseBody(record) => self.apply_phase_body(lsn, timestamp_ns, record),
            WalPayload::RelationLink(p) => self.apply_relation_link(lsn, timestamp_ns, p),
            WalPayload::RelationSupersede(p) => self.apply_relation_supersede(lsn, timestamp_ns, p),
            WalPayload::RelationTombstone(p) => self.apply_relation_tombstone(lsn, p),
        }
    }
}

// ---------------------------------------------------------------------------
// Family replay contracts. Each is implemented for `MetadataDb` in its
// family module and is reachable only through the sink dispatch above.
// ---------------------------------------------------------------------------

/// Replay of encode and memory field updates, implemented in [`memory`].
trait MemoryReplay {
    fn apply_encode(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &EncodePayload,
    ) -> Result<(), MetadataSinkError>;

    fn apply_update_kind(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UpdateKindPayload,
    ) -> Result<(), MetadataSinkError>;

    fn apply_update_session(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UpdateSessionPayload,
    ) -> Result<(), MetadataSinkError>;
}

/// Replay of the opaque-body `PhaseBody` records (entity, statement, schema,
/// space and session phases), implemented in [`phases`].
trait PhaseReplay {
    /// Apply one phase body, selected by its record kind. A kind this build
    /// does not replay is refused as corruption.
    fn apply_phase_body(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        record: &PhaseBodyRecord,
    ) -> Result<(), MetadataSinkError>;
}

/// Replay of `Link` / `Unlink`, implemented in [`edge`].
trait EdgeReplay {
    fn apply_link(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &LinkPayload,
    ) -> Result<(), MetadataSinkError>;

    fn apply_unlink(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &UnlinkPayload,
    ) -> Result<(), MetadataSinkError>;
}

/// Replay of `RelationLink` / `RelationSupersede` / `RelationTombstone`,
/// implemented in [`relation`].
trait RelationReplay {
    fn apply_relation_link(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &RelationLinkPayload,
    ) -> Result<(), MetadataSinkError>;

    fn apply_relation_supersede(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        p: &RelationSupersedePayload,
    ) -> Result<(), MetadataSinkError>;

    fn apply_relation_tombstone(
        &self,
        lsn: u64,
        p: &RelationTombstonePayload,
    ) -> Result<(), MetadataSinkError>;
}

// ---------------------------------------------------------------------------
// Shared helpers used by every family module.
// ---------------------------------------------------------------------------

impl MetadataDb {
    /// Apply a `next_lsn[()] = max(current, lsn + 1)` update inside an
    /// existing write transaction.
    fn bump_next_lsn_in_txn(
        &self,
        wtxn: &WriteTransaction,
        lsn: u64,
    ) -> Result<(), MetadataSinkError> {
        let mut t = wtxn.open_table(NEXT_LSN_TABLE).map_err(transient)?;
        let current = t.get(&()).map_err(transient)?.map_or(0, |a| a.value());
        let next = lsn.saturating_add(1).max(current);
        t.insert(&(), &next).map_err(transient)?;
        Ok(())
    }

    /// Bump `next_lsn` in its own transaction. Used by variants whose
    /// apply has no other table writes — TxnBegin/Commit/Abort,
    /// CheckpointBegin, and any `PhaseBody` record kind the dispatch
    /// does not decode.
    fn bump_next_lsn(&self, lsn: u64) -> Result<(), MetadataSinkError> {
        let wtxn = self.db().begin_write().map_err(transient)?;
        self.bump_next_lsn_in_txn(&wtxn, lsn)?;
        wtxn.commit().map_err(transient)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Free helpers shared across family modules.
// ---------------------------------------------------------------------------

/// Project an [`EdgePayload`] (the WAL-side, payload-flavoured shape)
/// to an [`EdgeData`] row (the redb-side, table-flavoured shape).
/// Used by the Encode recovery path — every WAL-replayed edge is
/// `derived_by::CLIENT` because recovery only sees what the live writer
/// recorded.
fn edge_payload_to_data(e: &EdgePayload, timestamp_ns: u64) -> EdgeData {
    EdgeData::new(e.weight, e.origin as u8, derived_by::CLIENT, timestamp_ns)
}

/// The tenant wall for a tombstone replay: does `record` name a row that
/// belongs to a different tenant than the one that issued the tombstone?
///
/// A tombstone record carries the `(namespace, space)` scope the write ran
/// under; `owner` is the scope the row it names actually belongs to, or
/// `None` when no such row is in the store. Both halves of the scope are
/// part of the answer — the namespace is the tenant wall, the space is the
/// app wall inside it, and a row is the record's to retire only when both
/// match exactly. There is no scope value that matches every tenant: the
/// system namespace and the all-zero space are ordinary owners, and a
/// record carrying them reaches only rows those same values own.
///
/// An absent row is not another tenant's. It is a record whose target was
/// never created, or has since been reclaimed, and the replay paths already
/// reproduce the write path's refusal for it.
fn names_another_tenants_row(owner: Option<RowScope>, record: RowScope) -> bool {
    matches!(owner, Some(owner) if owner != record)
}

/// Wrap any redb / storage error as [`MetadataSinkError::Transient`].
/// Every redb call inside an apply path runs through this — recovery
/// surfaces the same error taxonomy regardless of which family wrote
/// the offending row.
fn transient<E: std::fmt::Display>(e: E) -> MetadataSinkError {
    MetadataSinkError::Transient(format!("{e}"))
}

/// Whether a space/session registry rejection during replay means the record's
/// effect is no longer possible, rather than that the store is damaged.
///
/// A space key is destroyed by a purge, and a destroyed space key is never
/// re-minted: the destruction is a signed record and the identity of a
/// re-created space is a new identity with a new id. So a record that would
/// provision a space whose key is destroyed names an effect that cannot be
/// produced by anything, ever — the purge is the guarantee, not a fault.
/// Replay files the same refusal the write path filed and leaves the registry
/// alone.
///
/// Everything else is damage or absence of key material: redb storage and
/// table faults, a deployment with no keystore attached, a handle keying a
/// different space, and every other keystore failure. Those say the substrate
/// is wrong, and recovery still refuses to come up on them.
fn registry_rejection_is_replayable(e: &crate::registry::RegistryError) -> bool {
    use crate::registry::keys::SpaceKeyError;
    use crate::registry::RegistryError;
    match e {
        RegistryError::SpaceKey(SpaceKeyError::Keystore(k)) => {
            matches!(k, brain_crypto::KeystoreError::SpaceKeyDestroyed { .. })
        }
        RegistryError::SpaceKey(SpaceKeyError::NoKeyMaterial)
        | RegistryError::SpaceKey(SpaceKeyError::WrongScope { .. })
        | RegistryError::Storage(_)
        | RegistryError::Table(_) => false,
    }
}

#[derive(Debug, thiserror::Error)]
enum SchemaReplayError {
    #[error("schema_update decode: {0}")]
    Body(#[from] phase_bodies::PhaseBodyError),
    #[error("schema blob not UTF-8: {0}")]
    Utf8(#[from] std::str::Utf8Error),
    #[error("schema drop blob not valid json: {0}")]
    DropJson(#[from] serde_json::Error),
    #[error("schema_update carried unknown drop kind {0}")]
    UnknownDropKind(u8),
    #[error("schema re-parse: {0}")]
    Parse(#[from] brain_protocol::schema::ParseError),
    #[error("schema re-validate failed with {} errors", .0.len())]
    Validation(brain_protocol::schema::ValidationErrors),
    #[error("schema store: {0}")]
    Store(#[from] crate::schema::store::SchemaStoreError),
    #[error("schema apply: {0}")]
    Apply(#[from] crate::schema::apply::SchemaApplyError),
    #[error("schema predicate delta: {0}")]
    Predicate(#[from] crate::schema::predicate::PredicateOpError),
    #[error("schema relation type delta: {0}")]
    RelationType(#[from] crate::relation::types::RelationTypeOpError),
    #[error("schema extractor delta: {0}")]
    Extractor(#[from] crate::extractor::ops::ExtractorOpError),
}

enum SchemaReplayDisposition {
    Refusal(&'static str),
    Transient,
    Corruption,
}

impl SchemaReplayError {
    fn disposition(&self) -> SchemaReplayDisposition {
        use crate::entity::types::EntityTypeOpError as EntityType;
        use crate::schema::apply::SchemaApplyError as Apply;
        use crate::schema::hierarchy::HierarchyError as Hierarchy;
        use crate::schema::kind::KindOpError as Kind;
        use crate::schema::store::SchemaStoreError as Store;
        use SchemaReplayDisposition::{Corruption, Refusal, Transient};
        use SchemaReplayError as Error;

        match self {
            Error::Parse(_) => Refusal("parse"),
            Error::Validation(_) => Refusal("validation"),
            Error::Store(Store::Apply(e)) | Error::Apply(e) => match e {
                Apply::EntityType(EntityType::AlreadyExists { .. }) => Refusal("already_exists"),
                Apply::EntityType(EntityType::Storage(_) | EntityType::Table(_))
                | Apply::Kind(Kind::Storage(_) | Kind::Table(_) | Kind::Commit(_))
                | Apply::Hierarchy(Hierarchy::Storage(_) | Hierarchy::Table(_))
                | Apply::Storage(_)
                | Apply::Table(_) => Transient,
                Apply::Predicate(e) => predicate_replay_disposition(e),
                Apply::RelationType(e) => relation_type_replay_disposition(e),
                Apply::Extractor(e) => extractor_replay_disposition(e),
                Apply::Kind(Kind::Capacity) => Refusal("kind_capacity"),
                Apply::Kind(Kind::Conflict(_)) => Refusal("kind_conflict"),
                Apply::Hierarchy(
                    Hierarchy::NotFound(_)
                    | Hierarchy::TierTooLow { .. }
                    | Hierarchy::AlreadyCyclic { .. }
                    | Hierarchy::WouldCloseCycle { .. }
                    | Hierarchy::SearchTooLarge(_),
                ) => Refusal("hierarchy"),
                Apply::Hierarchy(Hierarchy::KeyDecode(_)) | Apply::ExtractorEncode(_) => Corruption,
            },
            Error::Store(Store::Predicate(e)) | Error::Predicate(e) => {
                predicate_replay_disposition(e)
            }
            Error::RelationType(e) => relation_type_replay_disposition(e),
            Error::Extractor(e) => extractor_replay_disposition(e),
            Error::Store(Store::Storage(_) | Store::Table(_) | Store::Transaction(_)) => Transient,
            Error::Store(Store::VersionOverflow { .. }) => Refusal("version_overflow"),
            Error::Store(Store::Encode(_))
            | Error::Body(_)
            | Error::Utf8(_)
            | Error::DropJson(_)
            | Error::UnknownDropKind(_) => Corruption,
        }
    }

    fn into_sink_error(self) -> MetadataSinkError {
        match self.disposition() {
            SchemaReplayDisposition::Transient => transient(self),
            SchemaReplayDisposition::Corruption | SchemaReplayDisposition::Refusal(_) => {
                MetadataSinkError::Corruption(self.to_string())
            }
        }
    }
}

fn predicate_replay_disposition(
    e: &crate::schema::predicate::PredicateOpError,
) -> SchemaReplayDisposition {
    use crate::schema::predicate::PredicateOpError::*;
    use SchemaReplayDisposition::*;
    match e {
        InvalidIdentifier { .. } => Refusal("invalid_identifier"),
        AlreadyExists { .. } => Refusal("already_exists"),
        Storage(_) | Table(_) => Transient,
        NotFound(_) => Refusal("not_found"),
        Dependency(_) => Corruption,
    }
}

fn relation_type_replay_disposition(
    e: &crate::relation::types::RelationTypeOpError,
) -> SchemaReplayDisposition {
    use crate::relation::types::RelationTypeOpError::*;
    use SchemaReplayDisposition::*;
    match e {
        InvalidIdentifier { .. } => Refusal("invalid_identifier"),
        AlreadyExists { .. } => Refusal("already_exists"),
        Storage(_) | Table(_) => Transient,
    }
}

fn extractor_replay_disposition(
    e: &crate::extractor::ops::ExtractorOpError,
) -> SchemaReplayDisposition {
    use crate::extractor::ops::ExtractorOpError::*;
    use SchemaReplayDisposition::*;
    match e {
        InvalidIdentifier { .. } => Refusal("invalid_identifier"),
        AlreadyExists { .. } => Refusal("already_exists"),
        Storage(_) | Table(_) => Transient,
        NotFound { .. } | NotSystemNamespace(_) => Corruption,
    }
}

/// An absent schema version means the live writer refused the update or
/// never committed it, or a space purge removed the version. The writer
/// commits the version row and idempotency stamp together, and only a space
/// purge removes the version row. Skipping a deterministic apply-rule refusal
/// reproduces a reachable state. Substrate faults and undecodable bodies are
/// never skipped.
fn schema_rejection_is_replayable(e: &SchemaReplayError) -> bool {
    matches!(e.disposition(), SchemaReplayDisposition::Refusal(_))
}

// ---------------------------------------------------------------------------
// Suppress unused-import warning for types referenced only in the docs/
// match arms above.
// ---------------------------------------------------------------------------

const _: fn() = || {
    let _: Option<EdgeKey> = None;
    let _: Option<EdgeKind> = None;
};

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// Collect the events a replay emits, so a test can assert what an operator
/// sees. A skip that logs nothing leaves no handle on the refused write, so
/// the warning is part of the replay contract, not decoration.
#[cfg(all(test, not(miri)))]
mod log_capture {
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    /// One event, with its fields flattened to strings.
    #[derive(Clone, Debug)]
    pub struct Logged {
        pub target: String,
        pub level: Level,
        fields: Vec<(String, String)>,
    }

    impl Logged {
        pub fn field(&self, name: &str) -> Option<&str> {
            self.fields
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        }
    }

    struct Fields(Vec<(String, String)>);

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.push((field.name().to_owned(), format!("{value:?}")));
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.push((field.name().to_owned(), value.to_owned()));
        }
    }

    struct Collector(Arc<Mutex<Vec<Logged>>>);

    impl Subscriber for Collector {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {}

        fn record_follows_from(&self, _: &Id, _: &Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields(Vec::new());
            event.record(&mut fields);
            self.0.lock().unwrap().push(Logged {
                target: event.metadata().target().to_owned(),
                level: *event.metadata().level(),
                fields: fields.0,
            });
        }

        fn enter(&self, _: &Id) {}

        fn exit(&self, _: &Id) {}
    }

    /// Run `f` with every event collected, and return them alongside its
    /// result.
    pub fn capture<T>(f: impl FnOnce() -> T) -> (T, Vec<Logged>) {
        let sink = Arc::new(Mutex::new(Vec::new()));
        let out = tracing::subscriber::with_default(Collector(sink.clone()), f);
        let events = sink.lock().unwrap().clone();
        (out, events)
    }

    /// The single `warn` a replay skip emits on the recovery target. Panics
    /// unless exactly one is present, because an operator reading two
    /// warnings for one record cannot tell which write produced it.
    pub fn one_recovery_warning(events: &[Logged]) -> &Logged {
        let mut warnings = events
            .iter()
            .filter(|e| e.target == "brain_metadata::recovery" && e.level == Level::WARN);
        let first = warnings
            .next()
            .expect("the skip must leave one warning on brain_metadata::recovery");
        assert!(
            warnings.next().is_none(),
            "exactly one warning per skipped record",
        );
        first
    }

    /// Assert the replay warned about nothing. A record that applies, and a
    /// re-replay of one that already applied, are both ordinary recovery —
    /// an operator who sees a refusal warning for either cannot tell the
    /// real refusals from the noise.
    pub fn no_recovery_warnings(events: &[Logged]) {
        let noise: Vec<&str> = events
            .iter()
            .filter(|e| e.target == "brain_metadata::recovery" && e.level == Level::WARN)
            .map(|e| e.field("message").unwrap_or("<no message>"))
            .collect();
        assert!(
            noise.is_empty(),
            "replay warned about a record that applied: {noise:?}",
        );
    }
}

/// Prerequisites a relation record's replay reads out of the store: the
/// endpoint entity rows and the registered relation type. A relation create
/// replays only against a store that already holds both.
#[cfg(all(test, not(miri)))]
mod relation_prereqs {
    use crate::entity::ops::{entity_put_named, normalize_name};
    use crate::relation::types::relation_type_intern;
    use crate::tables::scope::{DeclScope, RowScope};
    use crate::MetadataDb;
    use brain_core::{Cardinality, Entity, EntityId, RelationTypeId, SessionId};

    /// Register one entity row per id in `scope` and intern `type_name` in
    /// `namespace`, returning the interned relation type id. Entity names are
    /// derived from the id so a caller may register any set in one call.
    pub fn register(
        db: &MetadataDb,
        scope: RowScope,
        namespace: &str,
        type_name: &str,
        cardinality: Cardinality,
        is_symmetric: bool,
        entities: &[EntityId],
    ) -> RelationTypeId {
        let wtxn = db.write_txn().unwrap();
        let person = crate::test_support::fixture_entity_type(&wtxn, scope.namespace_id, "Person");
        for id in entities {
            let name = format!("endpoint-{}", uuid::Uuid::from_bytes(id.to_bytes()));
            let entity = Entity::new_active(*id, person, name.clone(), normalize_name(&name), 1);
            entity_put_named(
                &wtxn,
                &crate::tables::entity_mention::fixture_entity_keys(),
                scope,
                &entity,
                Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
                SessionId::DEFAULT,
                brain_core::MemoryId::from_raw(1),
                0,
            )
            .unwrap();
        }
        let ty = relation_type_intern(
            &wtxn,
            DeclScope::base(namespace),
            type_name,
            None,
            None,
            cardinality,
            is_symmetric,
            1,
            "",
            1,
        )
        .unwrap();
        wtxn.commit().unwrap();
        ty
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::memory_kind_byte::memory_kind_to_u8;
    use crate::tables::checkpoint::CHECKPOINTS_TABLE;
    use crate::tables::edge::{EDGES_REVERSE_TABLE, EDGES_TABLE};
    use crate::tables::idempotency::{response_kind, IDEMPOTENCY_TABLE};
    use crate::tables::memory::{
        flags, space_timeline_session_id, MEMORIES_BY_SCOPE_TABLE,
        MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    };
    use crate::tables::memory_artifacts::{ArtifactSection, ARTIFACT_SECTIONS_TABLE};
    use crate::tables::memory_payload::artifact_sections_present;
    use crate::tables::relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE};
    use crate::tables::slot_version::SLOT_VERSIONS_TABLE;
    use crate::tables::text::TEXTS_TABLE;
    use brain_core::{EdgeKind, EdgeOrigin, MemoryId, MemoryKind, RequestId, SessionId, SpaceId};
    use brain_storage::wal::payload::{
        CheckpointBeginPayload, CheckpointEndPayload, EdgePayload, EncodePayload, ForgetMode,
        ForgetPayload, ForgetReason, LinkPayload, ReclaimPayload, RestorePayload, TxnBeginPayload,
        UnlinkPayload, UpdateKindPayload, UpdateSessionPayload, WalPayload,
    };
    use redb::TableHandle;
    use std::path::PathBuf;

    #[test]
    fn schema_replay_never_skips_redb_errors() {
        use crate::entity::types::EntityTypeOpError as EntityType;
        use crate::extractor::ops::ExtractorOpError as Extractor;
        use crate::relation::types::RelationTypeOpError as RelationType;
        use crate::schema::apply::SchemaApplyError as Apply;
        use crate::schema::hierarchy::HierarchyError as Hierarchy;
        use crate::schema::kind::KindOpError as Kind;
        use crate::schema::predicate::PredicateOpError as Predicate;
        use crate::schema::store::SchemaStoreError as Store;
        use SchemaReplayError as Error;

        let storage = || redb::StorageError::Io(std::io::Error::other("disk"));
        let table = || redb::TableError::TableDoesNotExist("schema".into());
        for error in [
            Error::Store(Store::Storage(storage())),
            Error::Store(Store::Table(table())),
            Error::Store(Store::Transaction(storage().into())),
            Error::Store(Store::Apply(Apply::Storage(storage()))),
            Error::Apply(Apply::Table(table())),
            Error::Apply(Apply::EntityType(EntityType::Storage(storage()))),
            Error::Apply(Apply::EntityType(EntityType::Table(table()))),
            Error::Apply(Apply::Kind(Kind::Storage(storage()))),
            Error::Apply(Apply::Kind(Kind::Table(table()))),
            Error::Apply(Apply::Kind(Kind::Commit(storage().into()))),
            Error::Apply(Apply::Hierarchy(Hierarchy::Storage(storage()))),
            Error::Apply(Apply::Hierarchy(Hierarchy::Table(table()))),
            Error::Apply(Apply::Predicate(Predicate::Storage(storage()))),
            Error::Store(Store::Predicate(Predicate::Table(table()))),
            Error::Predicate(Predicate::Storage(storage())),
            Error::Predicate(Predicate::Table(table())),
            Error::Apply(Apply::RelationType(RelationType::Storage(storage()))),
            Error::Apply(Apply::RelationType(RelationType::Table(table()))),
            Error::RelationType(RelationType::Storage(storage())),
            Error::RelationType(RelationType::Table(table())),
            Error::Apply(Apply::Extractor(Extractor::Storage(storage()))),
            Error::Apply(Apply::Extractor(Extractor::Table(table()))),
            Error::Extractor(Extractor::Storage(storage())),
            Error::Extractor(Extractor::Table(table())),
        ] {
            assert!(!schema_rejection_is_replayable(&error), "{error:?}");
            assert!(matches!(
                error.into_sink_error(),
                MetadataSinkError::Transient(_)
            ));
        }
    }

    #[test]
    fn schema_replay_skips_apply_rule_refusals() {
        use crate::entity::types::EntityTypeOpError as EntityType;
        use crate::extractor::ops::ExtractorOpError as Extractor;
        use crate::relation::types::RelationTypeOpError as RelationType;
        use crate::schema::apply::SchemaApplyError as Apply;
        use crate::schema::hierarchy::HierarchyError as Hierarchy;
        use crate::schema::kind::KindOpError as Kind;
        use crate::schema::predicate::PredicateOpError as Predicate;
        use crate::schema::store::SchemaStoreError as Store;
        use brain_core::{EntityId, ExtractorId, PredicateId, RelationTypeId, TrustTier};
        use brain_protocol::schema::{ParseError, ValidationError, ValidationErrorCode};
        use SchemaReplayError as Error;

        let qname = || "tenant:item".to_owned();
        let predicate_id = PredicateId::from(1);
        let entity = EntityId::from([1; 16]);
        for error in [
            Error::Parse(ParseError::Syntax {
                line: 1,
                col: 1,
                message: "expected declaration".into(),
            }),
            Error::Validation(vec![ValidationError {
                code: ValidationErrorCode::DuplicateDefinition,
                message: "duplicate declaration".into(),
                source_span: None,
            }]),
            Error::Apply(Apply::Kind(Kind::Conflict(qname()))),
            Error::Apply(Apply::Kind(Kind::Capacity)),
            Error::Apply(Apply::Hierarchy(Hierarchy::NotFound(RelationTypeId::from(
                1,
            )))),
            Error::Apply(Apply::Hierarchy(Hierarchy::TierTooLow {
                qname: qname(),
                tier: TrustTier::Observed,
            })),
            Error::Apply(Apply::Hierarchy(Hierarchy::AlreadyCyclic {
                qname: qname(),
                entity,
            })),
            Error::Apply(Apply::Hierarchy(Hierarchy::WouldCloseCycle {
                from: entity,
                to: EntityId::from([2; 16]),
            })),
            Error::Apply(Apply::Hierarchy(Hierarchy::SearchTooLarge(1))),
            Error::Store(Store::VersionOverflow {
                namespace: "tenant".into(),
            }),
            Error::Predicate(Predicate::NotFound(predicate_id)),
            Error::Apply(Apply::Predicate(Predicate::NotFound(predicate_id))),
            Error::Store(Store::Predicate(Predicate::NotFound(predicate_id))),
            Error::Predicate(Predicate::InvalidIdentifier {
                reason: "invalid name".into(),
            }),
            Error::Predicate(Predicate::AlreadyExists {
                qname: qname(),
                existing_id: predicate_id,
            }),
            Error::RelationType(RelationType::InvalidIdentifier {
                reason: "invalid name".into(),
            }),
            Error::RelationType(RelationType::AlreadyExists {
                qname: qname(),
                existing_id: RelationTypeId::from(1),
            }),
            Error::Extractor(Extractor::InvalidIdentifier {
                reason: "invalid name".into(),
            }),
            Error::Extractor(Extractor::AlreadyExists {
                qname: qname(),
                existing_id: ExtractorId::from(1),
            }),
            Error::Apply(Apply::EntityType(EntityType::AlreadyExists {
                name: "Person".into(),
                existing_id: brain_core::EntityType::PERSON_ID,
            })),
        ] {
            assert!(schema_rejection_is_replayable(&error), "{error:?}");
        }
    }

    #[test]
    fn schema_replay_never_skips_corruption() {
        use crate::extractor::ops::ExtractorOpError as Extractor;
        use crate::schema::apply::SchemaApplyError as Apply;
        use crate::schema::hierarchy::HierarchyError as Hierarchy;
        use crate::schema::predicate::PredicateOpError as Predicate;
        use crate::schema::store::SchemaStoreError as Store;
        use crate::tables::edge::EdgeKeyError;
        use brain_core::ExtractorId;
        use SchemaReplayError as Error;

        let invalid_utf8 = [u8::MAX; 1];
        for error in [
            SchemaReplayError::Body(phase_bodies::PhaseBodyError::Decode(
                "invalid archive".into(),
            )),
            SchemaReplayError::Utf8(
                String::from_utf8(invalid_utf8.to_vec())
                    .unwrap_err()
                    .utf8_error(),
            ),
            SchemaReplayError::DropJson(
                serde_json::from_str::<serde_json::Value>("{").unwrap_err(),
            ),
            SchemaReplayError::UnknownDropKind(u8::MAX),
            Error::Store(Store::Encode("schema encoding fault".into())),
            Error::Apply(Apply::ExtractorEncode("extractor encoding fault".into())),
            Error::Apply(Apply::Hierarchy(Hierarchy::KeyDecode(EdgeKeyError::Short(
                0,
            )))),
            Error::Predicate(Predicate::Dependency("statement index fault".into())),
            Error::Extractor(Extractor::NotFound {
                id: ExtractorId::from(1),
            }),
            Error::Extractor(Extractor::NotSystemNamespace("tenant".into())),
        ] {
            assert!(!schema_rejection_is_replayable(&error), "{error:?}");
            assert!(matches!(
                error.into_sink_error(),
                MetadataSinkError::Corruption(_)
            ));
        }
    }

    fn db_path(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("sink.redb")
    }

    fn aid(byte: u8) -> SpaceId {
        let mut b = [0u8; 16];
        b[15] = byte;
        b.into()
    }

    fn rid(byte: u8) -> RequestId {
        let mut b = [0u8; 16];
        b[15] = byte;
        RequestId::from(b)
    }

    fn mid(slot: u64, version: u32) -> MemoryId {
        MemoryId::pack(1, slot, version)
    }

    fn sample_encode(slot: u64, byte: u8) -> EncodePayload {
        sample_encode_in_scope(
            slot,
            byte,
            crate::RowScope::from_bytes(u32::from(byte), aid(byte).into()),
        )
    }

    fn sample_encode_in_scope(slot: u64, byte: u8, scope: crate::RowScope) -> EncodePayload {
        encode_of(mid(slot, 1), byte, scope)
    }

    fn encode_of(memory_id: MemoryId, byte: u8, scope: crate::RowScope) -> EncodePayload {
        let keys = crate::tables::entity_mention::fixture_entity_keys();
        let sealed = crate::recovery::memory::seal_encode_payloads(
            Some(&keys as &dyn crate::tables::entity_mention::SubjectDataKeys),
            scope,
            memory_id,
            None,
            &format!("text for memory {byte}"),
            &vec![0.0; brain_core::VECTOR_DIM],
        )
        .expect("the fixture key source holds the space-level payload key");
        EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id,
            request_id: rid(byte),
            space_id: scope.space(),
            namespace_id: brain_core::NamespaceId::from(scope.namespace_id),
            session_id: SessionId(42),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [byte; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash: [byte; 32],
            response_payload: vec![],
            deduplicate: false,
            content_hash: None,
            created_at_unix_nanos: TS,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        }
    }

    const TS: u64 = 1_700_000_000_000_000_000;

    // ---------- durable_lsn ----------

    #[test]
    fn durable_lsn_fresh_is_zero() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        assert_eq!(db.durable_lsn(), 0);
    }

    #[test]
    fn durable_lsn_persists_across_reopens() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        {
            let db = MetadataDb::open(&path)
                .unwrap()
                .with_entity_keys(std::sync::Arc::new(
                    crate::tables::entity_mention::fixture_entity_keys(),
                ))
                .with_space_keys(std::sync::Arc::new(
                    crate::registry::keys::InMemorySpaceKeys::new(),
                ));
            db.apply(
                10,
                TS,
                &WalPayload::CheckpointBegin(CheckpointBeginPayload {
                    checkpoint_id: 1,
                    started_at_unix_nanos: TS,
                }),
            )
            .unwrap();
            db.apply(
                11,
                TS + 1000,
                &WalPayload::CheckpointEnd(CheckpointEndPayload {
                    checkpoint_id: 1,
                    durable_lsn: 100,
                    arena_capacity: 1024,
                }),
            )
            .unwrap();
            assert_eq!(db.durable_lsn(), 100);
        }
        let db = MetadataDb::open(&path)
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        assert_eq!(db.durable_lsn(), 100);
    }

    // ---------- Encode ----------

    #[test]
    fn encode_writes_all_expected_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let p = sample_encode(7, 7);
        let id_bytes = p.memory_id.to_be_bytes();
        let fp = p.embedding_model_fp;
        let req_bytes = <[u8; 16]>::from(p.request_id);
        let slot_id = p.memory_id.slot();
        let slot_version = p.memory_id.version();
        // The payload holds ciphertext; the plaintext this fixture sealed is
        // the only thing a read can be compared against.
        let expected_text = "text for memory 7".to_string();

        db.apply(1, TS, &WalPayload::Encode(p)).unwrap();

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id_bytes)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.kind, memory_kind_to_u8(MemoryKind::Episodic));
        assert_eq!(m.slot_id, slot_id);
        assert_eq!(m.slot_version, slot_version);
        // Replay rebuilds the row with the model that wrote it, not the
        // one running at recovery time.
        assert_eq!(m.embedding_model_fp, fp);

        // A replayed ENCODE seals its text under whichever key its own
        // subject column names — here none, so the space-level payload key.
        // The assertion is that it OPENS to the replayed text; comparing the
        // stored bytes to the plaintext would now be a comparison against
        // ciphertext and would pass on a row sealed under the wrong key.
        let t = rtxn.open_table(TEXTS_TABLE).unwrap();
        assert!(matches!(
            t.get(&id_bytes).unwrap().unwrap().value(),
            crate::tables::memory_payload::MemoryPayload::Space(_)
        ));
        drop(t);
        let row = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id_bytes)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(
            crate::TextReader::open(
                &rtxn,
                db.subject_keys(),
                crate::tables::scope::RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
            )
            .unwrap()
            .get_string_of_row(&row)
            .unwrap()
            .as_deref(),
            Some(expected_text.as_str())
        );

        let i = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        let entry = i.get(&req_bytes).unwrap().unwrap().value();
        assert_eq!(entry.response_kind, response_kind::ENCODE);
        assert_eq!(entry.memory_id_bytes, Some(id_bytes));

        let s = rtxn.open_table(SLOT_VERSIONS_TABLE).unwrap();
        assert_eq!(s.get(&slot_id).unwrap().unwrap().value(), slot_version);

        let n = rtxn.open_table(NEXT_LSN_TABLE).unwrap();
        assert_eq!(n.get(&()).unwrap().unwrap().value(), 2);
    }

    #[test]
    fn encode_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let p = sample_encode(5, 5);
        db.apply(1, TS, &WalPayload::Encode(p.clone())).unwrap();
        db.apply(1, TS, &WalPayload::Encode(p.clone())).unwrap();

        // Just one memory row.
        let rtxn = db.read_txn().unwrap();
        let mems = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let count: u64 = mems.iter().unwrap().count() as u64;
        assert_eq!(count, 1);
    }

    #[test]
    fn encode_with_multiple_edges_writes_all() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let mut p = sample_encode(1, 1);
        let mem_node = brain_core::NodeRef::Memory(p.memory_id);
        p.edges = vec![
            EdgePayload {
                source: mem_node,
                target: brain_core::NodeRef::Memory(mid(2, 1)),
                kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                weight: 0.8,
                origin: EdgeOrigin::Explicit,
            },
            EdgePayload {
                source: mem_node,
                target: brain_core::NodeRef::Memory(mid(3, 1)),
                kind: brain_core::EdgeKindRef::Builtin(EdgeKind::SimilarTo),
                weight: 0.6,
                origin: EdgeOrigin::AutoDerived,
            },
        ];
        db.apply(1, TS, &WalPayload::Encode(p)).unwrap();

        let rtxn = db.read_txn().unwrap();
        let out = rtxn.open_table(EDGES_TABLE).unwrap();
        // 1 Caused + 2 SimilarTo (direct + mirror) = 3 rows in EDGES_TABLE.
        let count: u64 = out.iter().unwrap().count() as u64;
        assert_eq!(count, 3);
    }

    // ---------- Forget ----------

    /// The scope `sample_encode(_, byte)` stamps on the row it writes. A
    /// mutation reaches that row only by naming this same scope, so a
    /// fixture that means "the owner's own forget" passes the owner's byte.
    fn scope_of(byte: u8) -> (brain_core::NamespaceId, brain_core::SpaceId) {
        (brain_core::NamespaceId::from(u32::from(byte)), aid(byte))
    }

    /// A forget issued by the tenant that owns `sample_encode(_, owner)`'s
    /// row. `byte` is the record's own request id, which is independent of
    /// the scope.
    fn forget_payload(id: MemoryId, byte: u8, mode: ForgetMode, owner: u8) -> ForgetPayload {
        let (namespace_id, space_id) = scope_of(owner);
        ForgetPayload {
            memory_id: id,
            request_id: rid(byte),
            space_id,
            namespace_id,
            mode,
            reason: ForgetReason::ClientRequest,
        }
    }

    /// A restore issued by the tenant that owns `sample_encode(_, owner)`'s
    /// row.
    fn restore_payload(id: MemoryId, byte: u8, owner: u8) -> RestorePayload {
        let (namespace_id, space_id) = scope_of(owner);
        RestorePayload {
            memory_id: id,
            request_id: rid(byte),
            space_id,
            namespace_id,
        }
    }

    #[cfg(target_os = "linux")]
    pub fn open_lifecycle_records(
        root: &std::path::Path,
    ) -> (
        MetadataDb,
        crate::PublishedSpaceRecords,
        crate::SpacePlacement,
    ) {
        open_lifecycle_records_for(root, crate::RowScope::new(scope_of(1).0, aid(1)))
    }

    #[cfg(target_os = "linux")]
    fn open_lifecycle_records_for(
        root: &std::path::Path,
        scope: crate::RowScope,
    ) -> (
        MetadataDb,
        crate::PublishedSpaceRecords,
        crate::SpacePlacement,
    ) {
        use crate::{
            GenerationKeyState, GenerationRootKeys, PublishedSpaceRecords, SpacePlacements,
            SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
        };
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
        use std::{num::NonZeroU64, sync::Arc};

        let namespace = scope.namespace();
        let catalog =
            NamespaceCatalog::reconcile(root, &[(namespace.raw(), "lifecycle".into())]).unwrap();
        let paths = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(paths.root()).unwrap();
        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        SpacePlacements::new(control.db(), paths.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();

        let mut publication = SpacePublicationContinuation::new(
            &control,
            &catalog,
            namespace,
            &mut custody,
            &ring,
            std::num::NonZeroUsize::new(1024 * 1024).unwrap(),
            limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            paths.uuid(),
            scope.space(),
            [4; 16],
            19,
            "lifecycle".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            publication.provision_first(registration).unwrap()
        else {
            panic!("SPACE_CREATE must publish the fixture space");
        };
        let active = publication
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let identity = active.intent().identity();
        let generation = SpaceGenerationPaths::new(root, &paths, identity).unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("published space must have a live generation key");
        };

        let pin = PublishedSpaceRecords::pin(&generation, active, snapshot).unwrap();
        let (db, pin) = pin
            .open_for_replay(std::num::NonZeroUsize::new(1024 * 1024).unwrap())
            .unwrap();
        let db = db
            .with_entity_keys(Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(Arc::new(crate::registry::keys::InMemorySpaceKeys::new()));
        (db, pin, active)
    }

    #[cfg(target_os = "linux")]
    pub fn lifecycle_encode(
        db: &MetadataDb,
        pin: &crate::PublishedSpaceRecords,
        active: crate::SpacePlacement,
        lsn: u64,
        at: u64,
        mut body: EncodePayload,
    ) {
        use brain_storage::wal::{payload::SpaceEncodePayload, record::Lsn};

        body.created_at_unix_nanos = at;
        body.content_hash = Some(*blake3::hash(body.request_id.0.as_bytes()).as_bytes());
        body.deduplicate = true;
        let record = SpaceEncodePayload::new(pin.identity(), body.request_id, body).unwrap();
        pin.commit_space_encode_with_keys(
            db,
            record.local_namespace(),
            active,
            Lsn(lsn),
            &record,
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap();
    }

    #[cfg(target_os = "linux")]
    pub fn lifecycle_group(
        pin: &crate::PublishedSpaceRecords,
        lsn: u64,
        at: u64,
        member: brain_storage::wal::payload::SpaceTransactionOperation,
    ) -> brain_storage::wal::payload::SpaceTransactionPayload {
        use brain_core::TxnId;
        use brain_storage::wal::payload::SpaceTransactionPayload;

        let group = SpaceTransactionPayload::new_group(
            pin.identity(),
            TxnId(uuid::Uuid::from_u128(u128::from(lsn))),
            at,
            vec![member],
        )
        .unwrap();
        SpaceTransactionPayload::decode(&group.encode_to_bytes()).unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_grouped_forget_restore_replay() {
        use crate::space_history::{HistoryChange, HistorySnapshot};
        use brain_storage::wal::payload::{SpaceTransactionOperation, SpaceTransactionPayload};
        use brain_storage::wal::record::Lsn;
        use std::num::NonZeroUsize;

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let ns = scope_of(1).0;
        let id = mid(1, 1);
        let seed = db.write_txn().unwrap();
        crate::test_support::write_memory(&seed, crate::RowScope::new(ns, aid(1)), id).unwrap();
        seed.commit().unwrap();

        let forget = lifecycle_group(
            &pin,
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Soft, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        );
        let restore = lifecycle_group(
            &pin,
            3,
            TS + 2,
            SpaceTransactionOperation::restore(restore_payload(id, 3, 1), [3; 32], TS + 2).unwrap(),
        );
        let apply = |lsn, group: &SpaceTransactionPayload| {
            pin.commit_space_transaction_without_keys(&db, ns, active, Lsn(lsn), group)
        };

        let incompatible_relations: redb::TableDefinition<u64, u64> =
            redb::TableDefinition::new(RELATION_BY_EVIDENCE_TABLE.name());
        let write = db.write_txn().unwrap();
        write.delete_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        write.open_table(incompatible_relations).unwrap();
        write.commit().unwrap();

        let before = db
            .read_txn()
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let read_counts = || {
            let read = db.read_txn().unwrap();
            let row = crate::registry::space_get(&read, ns.raw(), aid(1).into())
                .unwrap()
                .unwrap();
            (row.memory_count, row.tombstone_count)
        };
        let before_counts = read_counts();
        let error = apply(2, &forget).unwrap_err();
        assert_eq!(read_counts(), before_counts);
        assert!(
            matches!(&error, MetadataSinkError::Corruption(detail)
                if detail.contains(RELATION_BY_EVIDENCE_TABLE.name())),
            "{error}"
        );
        let read = db.read_txn().unwrap();
        let after = read
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(after.flags, before.flags);
        assert_eq!(
            after.tombstoned_at_unix_nanos,
            before.tombstoned_at_unix_nanos
        );
        assert!(
            crate::read_space_txn_receipt(&read, pin.identity(), forget.transaction_id())
                .unwrap()
                .is_none()
        );
        assert!(read
            .open_table(IDEMPOTENCY_TABLE)
            .unwrap()
            .get(<[u8; 16]>::from(rid(2)))
            .unwrap()
            .is_none());
        let history = |at| {
            let read = db.read_txn().unwrap();
            HistorySnapshot::open(&read, db.history_retention(), at)
                .unwrap()
                .timeline_page(id, None, NonZeroUsize::new(10).unwrap())
                .unwrap()
                .items
        };
        assert!(history(TS + 1).is_empty());
        drop(read);

        let write = db.write_txn().unwrap();
        write.delete_table(incompatible_relations).unwrap();
        write.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        write.commit().unwrap();
        for _ in 0..2 {
            apply(2, &forget).unwrap();
            assert!(!is_active(&db, id));
        }
        for _ in 0..2 {
            apply(3, &restore).unwrap();
            assert!(is_active(&db, id));
        }

        apply(2, &forget).unwrap();
        assert!(is_active(&db, id));

        let items = history(TS + 2);
        assert_eq!(items.len(), 2);
        for (position, expected) in [
            (
                2,
                HistoryChange::Forgotten(crate::space_history::HistoryForgetMode::Soft),
            ),
            (3, HistoryChange::Restored),
        ] {
            let entries = items
                .iter()
                .filter(|item| item.position.parts().1 == position)
                .collect::<Vec<_>>();
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].event.change, expected);
        }
    }

    /// A forget naming no memory is one the write path refused, and replay
    /// reproduces the refusal. The warning is the operator's only handle on
    /// which write produced the record, so the skip is not silent.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_refused_forget_leaves_the_operator_one_traceable_warning() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
        };
        // Seed one live memory so the table exists, then forget an id that
        // was never encoded.
        lifecycle_encode(&db, &pin, active, 1, TS, sample_encode(1, 1));
        let absent = MemoryId::pack(1, 4_000, 1);

        let (outcome, events) = log_capture::capture(|| {
            replay(
                88,
                TS + 1,
                SpaceTransactionOperation::forget(
                    forget_payload(absent, 9, ForgetMode::Soft, 1),
                    [88; 32],
                    TS + 1,
                )
                .unwrap(),
            )
        });
        outcome.expect("a refused forget must not fail the boot");

        let warning = log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("88"));
        assert_eq!(
            warning.field("skipped_id"),
            Some(format!("{absent:?}")).as_deref()
        );
        assert_eq!(warning.field("refusal"), Some("memory absent"));
    }

    /// A restore naming no memory is refused the same way, and a restore
    /// over a hard-forgotten row is a deliberate no-op rather than a
    /// refusal — so it warns about nothing.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_refused_restore_warns_but_a_hard_forgotten_row_does_not() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
        };
        let enc = sample_encode(1, 1);
        let hard_forgotten = enc.memory_id;
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        replay(
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(hard_forgotten, 2, ForgetMode::Hard, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        )
        .unwrap();

        let absent = MemoryId::pack(1, 4_001, 1);
        let (outcome, events) = log_capture::capture(|| {
            replay(
                90,
                TS + 2,
                SpaceTransactionOperation::restore(restore_payload(absent, 9, 1), [90; 32], TS + 2)
                    .unwrap(),
            )
        });
        outcome.expect("a refused restore must not fail the boot");
        let warning = log_capture::one_recovery_warning(&events);
        assert_eq!(warning.field("lsn"), Some("90"));
        assert_eq!(warning.field("refusal"), Some("memory absent"));

        let (outcome, events) = log_capture::capture(|| {
            replay(
                91,
                TS + 3,
                SpaceTransactionOperation::restore(
                    restore_payload(hard_forgotten, 10, 1),
                    [91; 32],
                    TS + 3,
                )
                .unwrap(),
            )
        });
        outcome.unwrap();
        log_capture::no_recovery_warnings(&events);
    }

    // -----------------------------------------------------------------
    // The tenant wall on a replayed memory mutation.
    //
    // A FORGET, a RESTORE, a LINK and an UNLINK each name their target by a
    // global id and carry the `(namespace, space)` their write ran under.
    // Replay touches a row only when that scope owns it. Every case below
    // runs the legitimate mutation alongside the refused one, so a wall that
    // refuses everything fails as loudly as one that refuses nothing, and
    // every case runs inside `log_capture::capture` so the callsite's
    // interest is never cached as "never" for the tests that follow.
    // -----------------------------------------------------------------

    /// Build a forget issued by an explicit tenant, for the scopes
    /// `scope_of` cannot name (a sibling space, the namespace base).
    fn forget_from(
        id: MemoryId,
        byte: u8,
        mode: ForgetMode,
        namespace: u32,
        space: [u8; 16],
    ) -> ForgetPayload {
        ForgetPayload {
            memory_id: id,
            request_id: rid(byte),
            space_id: SpaceId::from(space),
            namespace_id: brain_core::NamespaceId::from(namespace),
            mode,
            reason: ForgetReason::ClientRequest,
        }
    }

    fn is_active(db: &MetadataDb, id: MemoryId) -> bool {
        let rtxn = db.read_txn().unwrap();
        rtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .expect("the row is still in the store")
            .value()
            .flags
            & flags::ACTIVE
            != 0
    }

    fn edge_count(db: &MetadataDb) -> usize {
        let rtxn = db.read_txn().unwrap();
        rtxn.open_table(EDGES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count()
    }

    /// A forget issued by another NAMESPACE — the outer wall. The owner's own
    /// forget, replayed in the same run, still retires its memory.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_forget_from_another_namespace_leaves_the_owners_memory_active() {
        use brain_storage::wal::payload::{
            SpaceTransactionOperation, SpaceTransactionPayload, SpaceTransactionPayloadError,
        };
        use brain_storage::wal::record::Lsn;

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        lifecycle_encode(&db, &pin, active, 1, TS, enc);

        let member = SpaceTransactionOperation::forget(
            forget_from(id, 9, ForgetMode::Soft, 7, aid(1).into()),
            [9; 32],
            TS + 1,
        )
        .unwrap();
        let foreign = SpaceTransactionPayload::new_group(
            pin.identity(),
            brain_core::TxnId(uuid::Uuid::from_u128(9)),
            TS + 2,
            vec![member],
        );
        assert!(matches!(
            foreign,
            Err(SpaceTransactionPayloadError::Invalid(
                "FORGET memory belongs to another namespace"
            ))
        ));
        assert!(
            is_active(&db, id),
            "another namespace's forget must not retire the owner's memory"
        );
        assert_eq!(
            timeline_keys(&db).len(),
            1,
            "the owner's timeline entry stays",
        );

        let (outcome, events) = log_capture::capture(|| {
            replay(
                3,
                TS + 2,
                SpaceTransactionOperation::forget(
                    forget_payload(id, 2, ForgetMode::Soft, 1),
                    [3; 32],
                    TS + 2,
                )
                .unwrap(),
            )
        });
        outcome.unwrap();
        log_capture::no_recovery_warnings(&events);
        assert!(!is_active(&db, id), "the owner's own forget still applies");
    }

    /// A forget issued by another SPACE inside the owner's namespace — the
    /// inner wall.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_forget_from_another_space_leaves_the_owners_memory_active() {
        use brain_storage::wal::payload::SpaceTransactionOperation;
        use brain_storage::wal::record::Lsn;

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        lifecycle_encode(&db, &pin, active, 1, TS, enc);

        let sibling = brain_storage::SpaceIdentity::new(
            pin.identity().namespace(),
            aid(2),
            uuid::Uuid::from_u128(2),
        )
        .unwrap();
        let intruder = forget_from(id, 9, ForgetMode::Soft, 1, aid(2).into());
        let group = brain_storage::wal::payload::SpaceTransactionPayload::new_group(
            sibling,
            brain_core::TxnId(uuid::Uuid::from_u128(2)),
            TS + 1,
            vec![SpaceTransactionOperation::forget(intruder, [9; 32], TS + 1).unwrap()],
        )
        .unwrap();
        assert!(matches!(
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(2), &group),
            Err(MetadataSinkError::ScopeMismatch(_))
        ));
        assert!(
            is_active(&db, id),
            "a sibling space's forget must not retire the owner's memory"
        );
    }

    /// The question the whole wall turns on: the all-zero base space is
    /// byte-identical in every namespace, so a space compared alone would let
    /// one tenant's forget reach another's memory. A memory owned at the base
    /// space of namespace 1 is not reachable from the base space of namespace
    /// 2, and its own tenant still reaches it.
    #[test]
    fn the_base_space_is_not_shared_between_namespaces() {
        use crate::tables::scope::SPACE_BASE;

        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let enc = sample_encode_in_scope(1, 1, crate::RowScope::from_bytes(1, SPACE_BASE));
        let id = enc.memory_id;
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();

        let apply = |lsn, at, payload: &ForgetPayload| {
            let txn = db.write_txn().unwrap();
            db.forget_memory_in_txn(&txn, lsn, at, payload).unwrap();
            txn.commit()
        };

        let (outcome, events) = log_capture::capture(|| {
            apply(
                2,
                TS + 1,
                &forget_from(id, 9, ForgetMode::Soft, 2, SPACE_BASE),
            )
        });
        outcome.unwrap();
        let warning = log_capture::one_recovery_warning(&events);
        assert_eq!(
            warning.field("refusal"),
            Some("memory belongs to another tenant")
        );
        assert!(
            is_active(&db, id),
            "the base space is one owner per namespace, not a wildcard"
        );

        let (outcome, events) = log_capture::capture(|| {
            apply(
                3,
                TS + 2,
                &forget_from(id, 10, ForgetMode::Soft, 1, SPACE_BASE),
            )
        });
        outcome.unwrap();
        log_capture::no_recovery_warnings(&events);
        assert!(
            !is_active(&db, id),
            "the base space's own tenant still retires its memory"
        );
    }

    /// A restore issued by another tenant leaves a forgotten memory
    /// forgotten; the owner's own restore brings it back.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_restore_from_another_tenant_leaves_the_memory_forgotten() {
        use brain_storage::wal::payload::{
            SpaceTransactionOperation, SpaceTransactionPayload, SpaceTransactionPayloadError,
        };
        use brain_storage::wal::record::Lsn;

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        replay(
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Soft, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        )
        .unwrap();
        assert!(!is_active(&db, id));

        let intruder = RestorePayload {
            memory_id: id,
            request_id: rid(9),
            space_id: aid(1),
            namespace_id: brain_core::NamespaceId::from(7),
        };
        let member = SpaceTransactionOperation::restore(intruder, [9; 32], TS + 2).unwrap();
        let foreign = SpaceTransactionPayload::new_group(
            pin.identity(),
            brain_core::TxnId(uuid::Uuid::from_u128(9)),
            TS + 2,
            vec![member],
        );
        assert!(matches!(
            foreign,
            Err(SpaceTransactionPayloadError::Invalid(
                "RESTORE memory belongs to another namespace"
            ))
        ));
        assert!(
            !is_active(&db, id),
            "another tenant's restore must not resurrect the owner's memory"
        );
        assert!(
            timeline_keys(&db).is_empty(),
            "a refused restore refiles nothing",
        );

        let (outcome, events) = log_capture::capture(|| {
            replay(
                4,
                TS + 3,
                SpaceTransactionOperation::restore(restore_payload(id, 10, 1), [4; 32], TS + 3)
                    .unwrap(),
            )
        });
        outcome.unwrap();
        log_capture::no_recovery_warnings(&events);
        assert!(is_active(&db, id), "the owner's own restore still applies");
        assert_eq!(timeline_keys(&db).len(), 1);
    }

    /// A link issued by another tenant joins nothing, and an unlink issued by
    /// another tenant separates nothing. The owner's own link and unlink both
    /// still apply.
    #[test]
    fn edge_replay_refuses_a_record_from_another_tenant() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let a = sample_encode(1, 1);
        let b = sample_encode(2, 1);
        let (ida, idb) = (a.memory_id, b.memory_id);
        db.apply(1, TS, &WalPayload::Encode(a)).unwrap();
        db.apply(2, TS + 1, &WalPayload::Encode(b)).unwrap();

        let link = |namespace: u32| LinkPayload {
            source: brain_core::NodeRef::Memory(ida),
            target: brain_core::NodeRef::Memory(idb),
            edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
            weight: 0.9,
            origin: EdgeOrigin::Explicit,
            space_id: aid(1),
            namespace_id: brain_core::NamespaceId::from(namespace),
        };
        let unlink = |namespace: u32| UnlinkPayload {
            source: brain_core::NodeRef::Memory(ida),
            target: brain_core::NodeRef::Memory(idb),
            edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
            edge_seq: 0,
            space_id: aid(1),
            namespace_id: brain_core::NamespaceId::from(namespace),
        };

        let (outcome, events) =
            log_capture::capture(|| db.apply(3, TS + 2, &WalPayload::Link(link(7))));
        outcome.expect("a cross-tenant link is a skip, never a boot failure");
        assert_eq!(
            log_capture::one_recovery_warning(&events).field("refusal"),
            Some("edge endpoint belongs to another tenant")
        );
        assert_eq!(edge_count(&db), 0, "no edge over another tenant's memories");

        let (outcome, events) =
            log_capture::capture(|| db.apply(4, TS + 3, &WalPayload::Link(link(1))));
        outcome.unwrap();
        log_capture::no_recovery_warnings(&events);
        assert_eq!(edge_count(&db), 1, "the owner's own link still applies");

        let (outcome, events) =
            log_capture::capture(|| db.apply(5, TS + 4, &WalPayload::Unlink(unlink(7))));
        outcome.expect("a cross-tenant unlink is a skip, never a boot failure");
        assert_eq!(
            log_capture::one_recovery_warning(&events).field("refusal"),
            Some("edge endpoint belongs to another tenant")
        );
        assert_eq!(edge_count(&db), 1, "the owner's edge survives");

        let (outcome, events) =
            log_capture::capture(|| db.apply(6, TS + 5, &WalPayload::Unlink(unlink(1))));
        outcome.unwrap();
        log_capture::no_recovery_warnings(&events);
        assert_eq!(edge_count(&db), 0, "the owner's own unlink still applies");
    }

    /// Both endpoints are walled, in either position: an edge is the record's
    /// to write only when its tenant owns every memory the record names.
    #[test]
    fn edge_replay_refuses_a_record_with_one_foreign_endpoint_in_either_position() {
        for foreign_is_target in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(db_path(&dir))
                .unwrap()
                .with_entity_keys(std::sync::Arc::new(
                    crate::tables::entity_mention::fixture_entity_keys(),
                ))
                .with_space_keys(std::sync::Arc::new(
                    crate::registry::keys::InMemorySpaceKeys::new(),
                ));
            let owned = sample_encode(1, 1);
            let foreign = sample_encode(2, 7);
            let (own_id, foreign_id) = (owned.memory_id, foreign.memory_id);
            db.apply(1, TS, &WalPayload::Encode(owned)).unwrap();
            db.apply(2, TS + 1, &WalPayload::Encode(foreign)).unwrap();

            let (source, target) = if foreign_is_target {
                (own_id, foreign_id)
            } else {
                (foreign_id, own_id)
            };
            let (outcome, events) = log_capture::capture(|| {
                db.apply(
                    3,
                    TS + 2,
                    &WalPayload::Link(LinkPayload {
                        source: brain_core::NodeRef::Memory(source),
                        target: brain_core::NodeRef::Memory(target),
                        edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                        weight: 0.9,
                        origin: EdgeOrigin::Explicit,
                        space_id: aid(1),
                        namespace_id: brain_core::NamespaceId::from(1),
                    }),
                )
            });
            outcome.expect("a cross-tenant link is a skip, never a boot failure");
            assert_eq!(
                log_capture::one_recovery_warning(&events).field("refusal"),
                Some("edge endpoint belongs to another tenant"),
                "foreign_is_target={foreign_is_target}",
            );
            assert_eq!(
                edge_count(&db),
                0,
                "foreign_is_target={foreign_is_target}: no edge touching another tenant's memory",
            );
        }
    }

    /// A link naming a memory with no row in the store is skipped on replay
    /// as the write path acknowledges it without an edge: no warning, one
    /// debug event naming the refusal, no edge, and the LSN still advances.
    #[test]
    fn edge_replay_skips_a_link_naming_an_absent_endpoint() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let (outcome, events) = log_capture::capture(|| {
            db.apply(
                1,
                TS,
                &WalPayload::Link(LinkPayload {
                    source: brain_core::NodeRef::Memory(mid(1, 1)),
                    target: brain_core::NodeRef::Memory(mid(2, 1)),
                    edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                    weight: 0.5,
                    origin: EdgeOrigin::Explicit,
                    space_id: aid(1),
                    namespace_id: brain_core::NamespaceId::from(1),
                }),
            )
        });
        outcome.expect("a link to an absent endpoint is a skip, never a boot failure");
        log_capture::no_recovery_warnings(&events);
        let skipped: Vec<_> = events
            .iter()
            .filter(|e| e.target == "brain_metadata::recovery" && e.level == tracing::Level::DEBUG)
            .collect();
        assert_eq!(skipped.len(), 1, "one debug event for the skipped link");
        assert_eq!(skipped[0].field("lsn"), Some("1"));
        assert_eq!(
            skipped[0].field("refusal"),
            Some("edge endpoint does not exist")
        );
        assert_eq!(
            edge_count(&db),
            0,
            "no edge to a memory that does not exist"
        );
        let rtxn = db.read_txn().unwrap();
        let next_lsn = rtxn
            .open_table(NEXT_LSN_TABLE)
            .unwrap()
            .get(&())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(next_lsn, 2, "a skipped link still advances the LSN");
    }

    /// Grouped restore reactivates a soft-forgotten memory and clears
    /// tombstoned_at. Replaying the committed group leaves that state intact.
    #[cfg(target_os = "linux")]
    #[test]
    fn restore_replay_reactivates_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
                .unwrap();
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let key = id.to_be_bytes();
        lifecycle_encode(&db, &pin, active, 1, TS, enc);

        // Soft forget, then restore.
        replay(
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Soft, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        );
        replay(
            3,
            TS + 2,
            SpaceTransactionOperation::restore(restore_payload(id, 3, 1), [3; 32], TS + 2).unwrap(),
        );

        let check_active = |db: &MetadataDb| {
            let rtxn = db.read_txn().unwrap();
            let m = rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&key)
                .unwrap()
                .unwrap()
                .value();
            assert_ne!(m.flags & flags::ACTIVE, 0, "restore must re-set ACTIVE");
            assert_eq!(
                m.tombstoned_at_unix_nanos, None,
                "restore clears tombstoned_at"
            );
            assert_eq!(m.flags & flags::HARD_FORGOTTEN, 0);
        };
        check_active(&db);

        // Idempotent replay: applying the restore again changes nothing.
        replay(
            3,
            TS + 2,
            SpaceTransactionOperation::restore(restore_payload(id, 3, 1), [3; 32], TS + 2).unwrap(),
        );
        check_active(&db);
    }

    /// A restore against a hard-forgotten memory is a defensive no-op:
    /// hard FORGET is irreversible (invariant #6). The record is never
    /// emitted for one in production; recovery must not resurrect it.
    #[cfg(target_os = "linux")]
    #[test]
    fn restore_replay_leaves_hard_forgotten_untouched() {
        let dir = tempfile::tempdir().unwrap();
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
                .unwrap();
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let key = id.to_be_bytes();
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        replay(
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Hard, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        );

        replay(
            3,
            TS + 2,
            SpaceTransactionOperation::restore(restore_payload(id, 3, 1), [3; 32], TS + 2).unwrap(),
        );

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.flags & flags::ACTIVE, 0, "hard-forgotten stays inactive");
        assert_ne!(m.flags & flags::HARD_FORGOTTEN, 0);
    }

    /// Seed artifact sections for the hard-forget cleanup proof.
    fn seed_artifact(db: &MetadataDb, id: MemoryId) {
        use crate::tables::memory_payload as payload;
        let wtxn = db.write_txn().unwrap();
        let keying = payload::keying_of_row_in_write(&wtxn, id).unwrap();
        let keys = db.subject_keys();
        payload::put_artifacts_keyed(&wtxn, keys, &keying, id, br#"{"questions_revision":1}"#)
            .unwrap();
        wtxn.commit().unwrap();
    }

    /// Soft FORGET replay must converge on the live-apply end state:
    /// ACTIVE cleared, tombstoned_at stamped, HARD_FORGOTTEN NOT set, and
    /// the plaintext + artifact retained (reclamation purges those after
    /// grace). The pre-fix bug left ACTIVE set (resurrecting the memory)
    /// and never stamped tombstoned_at (blocking reclamation).
    #[cfg(target_os = "linux")]
    #[test]
    fn soft_forget_deactivates_without_hard_flag() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let key = id.to_be_bytes();
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        seed_artifact(&db, id);

        replay(
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Soft, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.flags & flags::ACTIVE, 0, "soft forget must clear ACTIVE");
        assert_eq!(m.tombstoned_at_unix_nanos, Some(TS + 1));
        assert_eq!(
            m.flags & flags::HARD_FORGOTTEN,
            0,
            "soft forget must NOT set HARD_FORGOTTEN"
        );
        assert_eq!(m.forgot_at_unix_nanos, None);

        // Plaintext + artifact + vector retained until grace.
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_some());
        assert!(
            artifact_sections_present(&rtxn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap(), id)
                .unwrap()
        );
        assert!(
            crate::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(key))
                .unwrap()
                .is_some()
        );
    }

    /// Hard FORGET replay: same deactivation as soft PLUS HARD_FORGOTTEN set
    /// and the recoverable plaintext-derived data (text + artifact + vector)
    /// purged, matching the live hard-forget apply and the arena replay.
    #[cfg(target_os = "linux")]
    #[test]
    fn memories_artifact_sections_lifecycle_hard_forget() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let key = id.to_be_bytes();
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        seed_artifact(&db, id);

        {
            let read = db.read_txn().unwrap();
            let sections = read.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
            for section in ArtifactSection::ALL {
                assert!(sections.get(section.key(id)).unwrap().is_some());
            }
        }
        let forget = lifecycle_group(
            &pin,
            2,
            TS + 5,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Hard, 1),
                [2; 32],
                TS + 5,
            )
            .unwrap(),
        );
        for _ in 0..2 {
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(2), &forget)
                .unwrap();
            let read = db.read_txn().unwrap();
            let sections = read.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
            for section in ArtifactSection::ALL {
                assert!(sections.get(section.key(id)).unwrap().is_none());
            }
        }

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.flags & flags::ACTIVE, 0);
        assert_ne!(m.flags & flags::HARD_FORGOTTEN, 0);
        assert_eq!(m.tombstoned_at_unix_nanos, Some(TS + 5));
        assert_eq!(m.forgot_at_unix_nanos, Some(TS + 5));

        // Recoverable data purged now (privacy escape hatch).
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        assert!(
            crate::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(key))
                .unwrap()
                .is_none()
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn replaying_an_encode_then_forget_sequence_moves_the_counters_once() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;

        let forget = lifecycle_group(
            &pin,
            2,
            TS + 1,
            SpaceTransactionOperation::forget(
                forget_payload(id, 2, ForgetMode::Soft, 1),
                [2; 32],
                TS + 1,
            )
            .unwrap(),
        );
        lifecycle_encode(&db, &pin, active, 1, TS, enc.clone());
        pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(2), &forget)
            .unwrap();

        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(2), &forget)
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        let space = crate::registry::space_get(&rtxn, 1, aid(1).into())
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                space.memory_count,
                space.tombstone_count,
                space.rows_scanned()
            ),
            (0, 1, 1),
        );
        let session = crate::session_get(&rtxn, 1, aid(1).into(), 42)
            .unwrap()
            .unwrap();
        assert_eq!(session.memory_count, 0);
        assert_eq!(
            rtxn.open_table(MEMORIES_BY_SCOPE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            1,
        );
        assert_eq!(
            rtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            1,
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn forget_and_restore_replay_move_space_counts_only_when_active_changes() {
        let dir = tempfile::tempdir().unwrap();
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
                .unwrap();
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let mut other = sample_encode(2, 1);
        let other_id = other.memory_id;
        other.request_id = rid(2);
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        lifecycle_encode(&db, &pin, active, 2, TS + 1, other);
        let assert_counts = |live, tombstoned, scanned| {
            let rtxn = db.read_txn().unwrap();
            let meta = crate::registry::space_get(&rtxn, 1, aid(1).into())
                .unwrap()
                .unwrap();
            let session = crate::session_get(&rtxn, 1, aid(1).into(), 42)
                .unwrap()
                .unwrap();
            assert_eq!(
                (meta.memory_count, meta.tombstone_count, meta.rows_scanned()),
                (live, tombstoned, scanned)
            );
            assert_eq!(u64::from(session.memory_count), live);
        };
        assert_counts(2, 0, 2);

        for _ in 0..2 {
            replay(
                3,
                TS + 2,
                SpaceTransactionOperation::forget(
                    forget_payload(id, 3, ForgetMode::Soft, 1),
                    [3; 32],
                    TS + 2,
                )
                .unwrap(),
            );
            assert_counts(1, 1, 2);
        }
        for _ in 0..2 {
            replay(
                4,
                TS + 3,
                SpaceTransactionOperation::restore(restore_payload(id, 4, 1), [4; 32], TS + 3)
                    .unwrap(),
            );
            assert_counts(2, 0, 2);
        }
        replay(
            5,
            TS + 4,
            SpaceTransactionOperation::forget(
                forget_payload(id, 5, ForgetMode::Soft, 1),
                [5; 32],
                TS + 4,
            )
            .unwrap(),
        );
        replay(
            6,
            TS + 5,
            SpaceTransactionOperation::forget(
                forget_payload(other_id, 6, ForgetMode::Soft, 1),
                [6; 32],
                TS + 5,
            )
            .unwrap(),
        );
        assert_counts(0, 2, 2);
    }

    /// FORGET replay is idempotent: applying the same record twice leaves
    /// exactly the same row state as applying it once (recovery may replay
    /// records already reflected in the checkpointed redb state).
    #[cfg(target_os = "linux")]
    #[test]
    fn forget_replay_is_idempotent() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        for mode in [ForgetMode::Soft, ForgetMode::Hard] {
            let dir = tempfile::tempdir().unwrap();
            let (db, pin, active) = open_lifecycle_records(dir.path());
            let replay = |lsn, at, member| {
                let group = lifecycle_group(&pin, lsn, at, member);
                pin.commit_space_transaction_without_keys(
                    &db,
                    scope_of(1).0,
                    active,
                    Lsn(lsn),
                    &group,
                )
            };
            let enc = sample_encode(1, 1);
            let id = enc.memory_id;
            let key = id.to_be_bytes();
            lifecycle_encode(&db, &pin, active, 1, TS, enc);
            seed_artifact(&db, id);

            replay(
                2,
                TS + 7,
                SpaceTransactionOperation::forget(forget_payload(id, 2, mode, 1), [2; 32], TS + 7)
                    .unwrap(),
            )
            .unwrap();
            let once = {
                let rtxn = db.read_txn().unwrap();
                rtxn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(&key)
                    .unwrap()
                    .unwrap()
                    .value()
            };

            // Replay the identical record.
            replay(
                2,
                TS + 7,
                SpaceTransactionOperation::forget(forget_payload(id, 2, mode, 1), [2; 32], TS + 7)
                    .unwrap(),
            )
            .unwrap();
            let space = crate::registry::space_get(&db.read_txn().unwrap(), 1, aid(1).into())
                .unwrap()
                .unwrap();
            assert_eq!(space.memory_count, 0);
            assert_eq!(space.tombstone_count, 1);
            assert_eq!(space.rows_scanned(), 1);
            let twice = {
                let rtxn = db.read_txn().unwrap();
                rtxn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .get(&key)
                    .unwrap()
                    .unwrap()
                    .value()
            };

            assert_eq!(
                once.flags, twice.flags,
                "flags stable across replay ({mode:?})"
            );
            assert_eq!(
                once.tombstoned_at_unix_nanos, twice.tombstoned_at_unix_nanos,
                "tombstoned_at stable across replay ({mode:?})"
            );
            assert_eq!(
                once.forgot_at_unix_nanos, twice.forgot_at_unix_nanos,
                "forgot_at stable across replay ({mode:?})"
            );
        }
    }

    // ---------- Forget recovery convergence chaos ----------

    /// Tiny deterministic PRNG (xorshift64*) so the chaos loop is
    /// reproducible per seed with no external dependency. Seeded through a
    /// fixed odd constant so seed 0 still yields a non-zero (never-stuck)
    /// state.
    struct ChaosRng(u64);
    impl ChaosRng {
        fn new(seed: u64) -> Self {
            Self(seed ^ 0x9E37_79B9_7F4A_7C15)
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        /// Uniform-ish index in `0..n` (`n` small, modulo bias negligible).
        fn below(&mut self, n: usize) -> usize {
            (self.next_u64() % n as u64) as usize
        }
        fn coin(&mut self) -> bool {
            self.next_u64() & 1 == 1
        }
    }

    struct ForgetCase {
        id: MemoryId,
        hard: bool,
        forget_lsn: u64,
        forget_ts: u64,
        forget_byte: u8,
    }

    fn text_present(db: &MetadataDb, id: MemoryId) -> bool {
        let rtxn = db.read_txn().unwrap();
        rtxn.open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_some()
    }

    fn artifact_present(db: &MetadataDb, id: MemoryId) -> bool {
        let rtxn = db.read_txn().unwrap();
        artifact_sections_present(&rtxn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap(), id).unwrap()
    }

    fn vector_present(db: &MetadataDb, id: MemoryId) -> bool {
        let rtxn = db.read_txn().unwrap();
        crate::memory_vector_pointer_get(&rtxn, id)
            .unwrap()
            .is_some()
    }

    /// Assert the recovered end state converges on the live-tombstone
    /// contract for every case in the set. The core invariant threaded
    /// through every branch: a forgotten memory is NEVER active after
    /// recovery (no resurrection).
    fn assert_forget_convergence(db: &MetadataDb, cases: &[ForgetCase], seed: u64) {
        for c in cases {
            let rtxn = db.read_txn().unwrap();
            let m = rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&c.id.to_be_bytes())
                .unwrap()
                .unwrap_or_else(|| panic!("seed {seed}: memory {:?} vanished", c.id))
                .value();
            drop(rtxn);

            // Core invariant — never resurrected, regardless of mode.
            assert_eq!(
                m.flags & flags::ACTIVE,
                0,
                "seed {seed}: forgotten memory {:?} is ACTIVE after recovery (resurrection)",
                c.id,
            );
            assert_eq!(
                m.tombstoned_at_unix_nanos,
                Some(c.forget_ts),
                "seed {seed}: tombstoned_at must be stamped for {:?}",
                c.id,
            );

            if c.hard {
                assert_ne!(
                    m.flags & flags::HARD_FORGOTTEN,
                    0,
                    "seed {seed}: hard-forgotten {:?} missing HARD_FORGOTTEN",
                    c.id,
                );
                assert_eq!(m.forgot_at_unix_nanos, Some(c.forget_ts));
                assert!(
                    !text_present(db, c.id),
                    "seed {seed}: hard-forget must purge text for {:?}",
                    c.id,
                );
                assert!(
                    !artifact_present(db, c.id),
                    "seed {seed}: hard-forget must purge artifact for {:?}",
                    c.id,
                );
                assert!(
                    !vector_present(db, c.id),
                    "seed {seed}: hard-forget must purge vector for {:?}",
                    c.id,
                );
            } else {
                assert_eq!(
                    m.flags & flags::HARD_FORGOTTEN,
                    0,
                    "seed {seed}: soft-forget must NOT set HARD_FORGOTTEN for {:?}",
                    c.id,
                );
                assert_eq!(m.forgot_at_unix_nanos, None);
                assert!(
                    text_present(db, c.id),
                    "seed {seed}: soft-forget must retain text for {:?}",
                    c.id,
                );
                assert!(
                    artifact_present(db, c.id),
                    "seed {seed}: soft-forget must retain artifact for {:?}",
                    c.id,
                );
                assert!(
                    vector_present(db, c.id),
                    "seed {seed}: soft-forget must retain vector for {:?}",
                    c.id,
                );
            }
        }
    }

    /// Reopening after encode and replaying grouped forgets in randomized
    /// order preserves soft-forgotten payloads and purges hard-forgotten
    /// payloads. Repeating the same replay preserves the resulting state.
    #[cfg(target_os = "linux")]
    #[test]
    fn forget_recovery_converges_and_never_resurrects_across_crash() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        for seed in 0u64..2 {
            let mut rng = ChaosRng::new(seed);
            let n = 6 + rng.below(7); // 6..=12 memories

            let dir = tempfile::tempdir().unwrap();
            let (db, pin, active) = open_lifecycle_records(dir.path());

            // ---- Phase 1: pre-crash committed state. ENCODE each memory
            // (redb-committed) + seed its derived artifact/vector rows, then
            // drop the handle to simulate the process crashing before the
            // next checkpoint captured any FORGET.
            let mut cases: Vec<ForgetCase> = Vec::with_capacity(n);
            {
                for i in 0..n {
                    let slot = (i as u64) + 1;
                    let byte = (i as u8) + 1;
                    let enc = sample_encode_in_scope(
                        slot,
                        byte,
                        crate::RowScope::new(scope_of(1).0, aid(1)),
                    );
                    let id = enc.memory_id;
                    lifecycle_encode(&db, &pin, active, (i as u64) + 1, TS + i as u64, enc);
                    seed_artifact(&db, id);
                    cases.push(ForgetCase {
                        id,
                        hard: rng.coin(),
                        // Forget groups are stamped after the encode prefix.
                        forget_lsn: (n as u64) + 1 + i as u64,
                        forget_ts: TS + 1_000 + i as u64,
                        // Offset well past the ENCODE request bytes so the
                        // FORGET idempotency rows never clobber ENCODE rows.
                        forget_byte: 100 + i as u8,
                    });
                }
                // db dropped here → crash before checkpoint.
            }

            // Randomize FORGET replay order (Fisher-Yates) to prove the
            // convergence is order-independent.
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = rng.below(i + 1);
                order.swap(i, j);
            }

            // ---- Phase 2: recovery. Reopen the same redb file and replay
            // the forget groups through the exact-space owner.
            drop(db);
            let (db, pin) = pin
                .open_for_replay(std::num::NonZeroUsize::new(1024 * 1024).unwrap())
                .unwrap();
            let replay = |db: &MetadataDb| {
                for &idx in &order {
                    let c = &cases[idx];
                    let mode = if c.hard {
                        ForgetMode::Hard
                    } else {
                        ForgetMode::Soft
                    };
                    let payload = forget_payload(c.id, c.forget_byte, mode, 1);
                    let member = SpaceTransactionOperation::forget(
                        payload,
                        [c.forget_byte; 32],
                        c.forget_ts,
                    )
                    .unwrap();
                    let group = lifecycle_group(&pin, c.forget_lsn, c.forget_ts, member);
                    pin.commit_space_transaction_without_keys(
                        db,
                        scope_of(1).0,
                        active,
                        Lsn(c.forget_lsn),
                        &group,
                    )
                    .unwrap();
                }
            };

            replay(&db);
            assert_forget_convergence(&db, &cases, seed);

            // ---- Replay-idempotency: applying the identical forget groups
            // a second time (as an interrupted-then-resumed recovery would)
            // leaves the same converged state.
            replay(&db);
            assert_forget_convergence(&db, &cases, seed);
        }
    }

    /// A soft FORGET followed by a hard FORGET of the same memory, replayed
    /// across a crash, must converge on the hard end state (purged +
    /// HARD_FORGOTTEN) and never resurrect. Guards the escalation ordering
    /// the chaos test randomizes away.
    #[cfg(target_os = "linux")]
    #[test]
    fn soft_then_hard_forget_recovery_converges_on_hard() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        let key = id.to_be_bytes();
        {
            lifecycle_encode(&db, &pin, active, 1, TS, enc);
            seed_artifact(&db, id);
            // crash before checkpoint
        }

        drop(db);
        let (db, pin) = pin
            .open_for_replay(std::num::NonZeroUsize::new(1024 * 1024).unwrap())
            .unwrap();
        for (lsn, at, request, mode) in [
            (2, TS + 1, 100, ForgetMode::Soft),
            (3, TS + 2, 101, ForgetMode::Hard),
        ] {
            let payload = forget_payload(id, request, mode, 1);
            let member = SpaceTransactionOperation::forget(payload, [request; 32], at).unwrap();
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
                .unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.flags & flags::ACTIVE, 0, "must not resurrect");
        assert_ne!(m.flags & flags::HARD_FORGOTTEN, 0);
        assert_eq!(m.tombstoned_at_unix_nanos, Some(TS + 2));
        assert_eq!(m.forgot_at_unix_nanos, Some(TS + 2));
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        assert!(
            crate::memory_vector_pointer_get(&rtxn, MemoryId::from_be_bytes(key))
                .unwrap()
                .is_none()
        );
    }

    // ---------- Link / Unlink ----------

    #[test]
    fn link_writes_both_edge_tables() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let a = sample_encode(1, 1);
        let b = sample_encode(2, 1);
        let (ida, idb) = (a.memory_id, b.memory_id);
        db.apply(1, TS, &WalPayload::Encode(a)).unwrap();
        db.apply(2, TS + 1, &WalPayload::Encode(b)).unwrap();
        db.apply(
            3,
            TS + 2,
            &WalPayload::Link(LinkPayload {
                source: brain_core::NodeRef::Memory(ida),
                target: brain_core::NodeRef::Memory(idb),
                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                weight: 0.9,
                origin: EdgeOrigin::Explicit,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(1),
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let out = rtxn.open_table(EDGES_TABLE).unwrap();
        let rev = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        assert_eq!(out.iter().unwrap().count(), 1);
        assert_eq!(rev.iter().unwrap().count(), 1);
    }

    #[test]
    fn unlink_removes_both_edges() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let a = sample_encode(1, 1);
        let b = sample_encode(2, 1);
        let src = brain_core::NodeRef::Memory(a.memory_id);
        let tgt = brain_core::NodeRef::Memory(b.memory_id);
        db.apply(1, TS, &WalPayload::Encode(a)).unwrap();
        db.apply(2, TS + 1, &WalPayload::Encode(b)).unwrap();
        db.apply(
            3,
            TS + 2,
            &WalPayload::Link(LinkPayload {
                source: src,
                target: tgt,
                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                weight: 0.9,
                origin: EdgeOrigin::Explicit,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(1),
            }),
        )
        .unwrap();
        assert_eq!(edge_count(&db), 1, "the link applied before the unlink");
        db.apply(
            4,
            TS + 3,
            &WalPayload::Unlink(UnlinkPayload {
                source: src,
                target: tgt,
                edge_kind: brain_core::EdgeKindRef::Builtin(EdgeKind::Caused),
                edge_seq: 0,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(1),
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            rtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
        assert_eq!(
            rtxn.open_table(EDGES_REVERSE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
    }

    // ---------- Reclaim ----------

    #[test]
    fn reclaim_advances_slot_version_and_deletes_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let enc = sample_encode(5, 5);
        let memory_id = enc.memory_id;
        let slot_id = memory_id.slot();
        let old_version = memory_id.version();
        let key = memory_id.to_be_bytes();
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        db.apply(
            2,
            TS + 1,
            &WalPayload::Reclaim(ReclaimPayload {
                slot_id,
                old_version,
                new_version: old_version + 1,
                memory_id,
                at_unix_nanos: TS + 1,
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&key)
            .unwrap()
            .is_none());
        assert_eq!(
            rtxn.open_table(SLOT_VERSIONS_TABLE)
                .unwrap()
                .get(&slot_id)
                .unwrap()
                .unwrap()
                .value(),
            old_version + 1
        );
    }

    // ---------- UpdateKind / UpdateSession ----------

    #[test]
    fn update_kind_changes_memory_kind() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        db.apply(
            2,
            TS + 1,
            &WalPayload::UpdateKind(UpdateKindPayload {
                memory_id: id,
                new_kind: MemoryKind::Semantic,
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.kind, memory_kind_to_u8(MemoryKind::Semantic));
    }

    #[test]
    fn update_session_changes_memory_session() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        db.apply(
            2,
            TS + 1,
            &WalPayload::UpdateSession(UpdateSessionPayload {
                memory_id: id,
                new_session_id: SessionId(999),
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.session_id, 999);
    }

    fn timeline_keys(db: &MetadataDb) -> Vec<Vec<u8>> {
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE).unwrap();
        t.iter()
            .unwrap()
            .map(|r| r.unwrap().0.value().to_vec())
            .collect()
    }

    // The timeline index files a memory under its current session: a session
    // move leaves exactly one entry, under the new session, and a later forget
    // erases it.
    #[cfg(target_os = "linux")]
    #[test]
    fn update_session_refiles_timeline_and_forget_then_erases_it() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        let dir = tempfile::tempdir().unwrap();
        let (db, pin, active) = open_lifecycle_records(dir.path());
        let replay = |lsn, at, member| {
            let group = lifecycle_group(&pin, lsn, at, member);
            pin.commit_space_transaction_without_keys(&db, scope_of(1).0, active, Lsn(lsn), &group)
        };
        let enc = sample_encode(1, 1);
        let id = enc.memory_id;
        lifecycle_encode(&db, &pin, active, 1, TS, enc);
        assert_eq!(timeline_keys(&db).len(), 1, "encode files one entry");
        assert_eq!(
            space_timeline_session_id(
                timeline_keys(&db)[0]
                    .as_slice()
                    .try_into()
                    .expect("timeline key")
            ),
            42,
            "filed under the encode's session"
        );

        db.apply(
            2,
            TS + 1,
            &WalPayload::UpdateSession(UpdateSessionPayload {
                memory_id: id,
                new_session_id: SessionId(999),
            }),
        )
        .unwrap();

        let keys = timeline_keys(&db);
        assert_eq!(
            keys.len(),
            1,
            "a session move refiles, it does not duplicate"
        );
        assert_eq!(
            space_timeline_session_id(keys[0].as_slice().try_into().expect("timeline key")),
            999,
            "filed under the new session"
        );

        replay(
            3,
            TS + 2,
            SpaceTransactionOperation::forget(
                forget_payload(id, 1, ForgetMode::Soft, 1),
                [3; 32],
                TS + 2,
            )
            .unwrap(),
        )
        .unwrap();
        assert!(
            timeline_keys(&db).is_empty(),
            "a forgotten memory holds no timeline entry"
        );
    }

    // ---------- Space stats ----------

    /// The owner byte of every memory the stats tests replay.
    const STATS_OWNER: u8 = 9;

    fn stats_db(dir: &tempfile::TempDir) -> MetadataDb {
        let db = MetadataDb::open(db_path(dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        seed_empty_stats(&db);
        db
    }

    /// Commit a ready, empty stats control row for the stats scope, so the
    /// first replayed write is maintained incrementally.
    fn seed_empty_stats(db: &MetadataDb) {
        use crate::space_stats::{SpaceStatsHeader, SPACE_STATS_TABLE};
        let scope = stats_scope();
        let key = (scope.namespace_id, scope.space_id_bytes, 0xff, 0, 0);
        let ready = SpaceStatsHeader::ready(Default::default());
        let txn = db.write_txn().unwrap();
        txn.open_table(SPACE_STATS_TABLE)
            .unwrap()
            .insert(key, ready.encode_for(&key).as_slice())
            .unwrap();
        txn.commit().unwrap();
    }

    fn stats_scope() -> crate::RowScope {
        let (namespace, space) = scope_of(STATS_OWNER);
        crate::RowScope::new(namespace, space)
    }

    fn stats_request(n: u64) -> RequestId {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&n.to_be_bytes());
        bytes[8] = 0x5A;
        RequestId::from(bytes)
    }

    fn stats_cardinality(db: &MetadataDb, dimension: crate::space_stats::StatsDimension) -> u64 {
        use crate::space_stats::{RedbSpaceStats, StatsAnswer, StatsProvider};
        let rtxn = db.read_txn().unwrap();
        match RedbSpaceStats::new(&rtxn, stats_scope())
            .cardinality(dimension)
            .unwrap()
        {
            StatsAnswer::Exact(members) => members,
            StatsAnswer::Unindexed => panic!("{dimension:?} is indexed"),
        }
    }

    /// The stored index is ready and every facet's cardinality equals a
    /// recount of the space's memory rows; a facet no row holds counts zero.
    fn assert_stats_match_recount(db: &MetadataDb, context: &str) {
        use crate::space_stats::{
            reconcile_space_stats, StatsBudget, StatsDimension, StatsImage, StatsReconcile,
        };
        use std::collections::HashMap;
        let scope = stats_scope();
        let wtxn = db.write_txn().unwrap();
        let outcome = reconcile_space_stats(&wtxn, &StatsBudget::PER_SPACE, scope).unwrap();
        wtxn.abort().unwrap();
        assert_eq!(outcome, StatsReconcile::Exact, "{context}");

        let mut recount: HashMap<StatsDimension, u64> = HashMap::new();
        let rtxn = db.read_txn().unwrap();
        for entry in rtxn.open_table(MEMORIES_TABLE).unwrap().iter().unwrap() {
            let (_, row) = entry.unwrap();
            let image = StatsImage::of(&row.value());
            if image.scope() == scope {
                for dimension in image.entries().iter() {
                    *recount.entry(dimension).or_default() += 1;
                }
            }
        }
        drop(rtxn);
        let first_day = TS / (86_400 * 1_000_000_000);
        let first_day = u32::try_from(first_day).unwrap();
        let probes = (0..=3)
            .map(StatsDimension::Kind)
            .chain([0, 1, 2, 42, 999].map(StatsDimension::Session))
            .chain([first_day, first_day + 1].map(StatsDimension::Day))
            .chain([StatsDimension::Tombstoned])
            .chain(recount.keys().copied());
        for dimension in probes {
            assert_eq!(
                stats_cardinality(db, dimension),
                recount.get(&dimension).copied().unwrap_or(0),
                "{context}: {dimension:?}"
            );
        }
    }

    #[test]
    fn replayed_kind_and_session_updates_move_only_their_stats_facet() {
        use crate::space_stats::StatsDimension::{Day, Kind, Session};
        let dir = tempfile::tempdir().unwrap();
        let db = stats_db(&dir);
        let enc = sample_encode(3, STATS_OWNER);
        let id = enc.memory_id;
        let day = TS / (86_400 * 1_000_000_000);
        let day = u32::try_from(day).unwrap();
        db.apply(1, TS, &WalPayload::Encode(enc)).unwrap();
        assert_eq!(stats_cardinality(&db, Kind(0)), 1);
        assert_eq!(stats_cardinality(&db, Session(42)), 1);
        assert_eq!(stats_cardinality(&db, Day(day)), 1);

        db.apply(
            2,
            TS + 1,
            &WalPayload::UpdateKind(UpdateKindPayload {
                memory_id: id,
                new_kind: MemoryKind::Semantic,
            }),
        )
        .unwrap();
        assert_eq!(stats_cardinality(&db, Kind(0)), 0);
        assert_eq!(stats_cardinality(&db, Kind(1)), 1);
        assert_eq!(stats_cardinality(&db, Session(42)), 1);
        assert_stats_match_recount(&db, "update kind");

        db.apply(
            3,
            TS + 2,
            &WalPayload::UpdateSession(UpdateSessionPayload {
                memory_id: id,
                new_session_id: SessionId(999),
            }),
        )
        .unwrap();
        assert_eq!(stats_cardinality(&db, Session(42)), 0);
        assert_eq!(stats_cardinality(&db, Session(999)), 1);
        assert_eq!(stats_cardinality(&db, Kind(1)), 1);
        assert_eq!(stats_cardinality(&db, Day(day)), 1);
        assert_stats_match_recount(&db, "update session");
    }

    /// A seeded sequence of replayed ENCODE, FORGET (soft and hard), RESTORE,
    /// UpdateKind, UpdateSession and Reclaim records over a small pool of
    /// slots, each slot reused at its next version after a reclaim. After
    /// every record the index equals a recount.
    #[cfg(target_os = "linux")]
    #[test]
    fn stats_equal_a_recount_after_every_replayed_memory_record() {
        use brain_storage::wal::{payload::SpaceTransactionOperation, record::Lsn};

        #[derive(Clone, Copy, PartialEq)]
        enum Row {
            Absent(u32),
            Live(u32),
            Forgotten(u32),
        }
        let kinds = [
            MemoryKind::Episodic,
            MemoryKind::Semantic,
            MemoryKind::Consolidated,
        ];
        for (seed, memory_budget) in [(0x9E37_79B9_7F4A_7C15_u64, 12), (0xD1B5_4A32_D192_ED03, 13)]
        {
            let dir = tempfile::tempdir().unwrap();
            let (db, pin, active) = open_lifecycle_records_for(dir.path(), stats_scope());
            seed_empty_stats(&db);
            let memory = |slot, version| MemoryId::pack(stats_scope().namespace_id, slot, version);
            let mut state = seed;
            let mut next = move || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let mut rows = [Row::Absent(1); 6];
            // Records applied per kind: encode, kind, session, forget,
            // restore, reclaim.
            let mut applied = [0u32; 6];
            for lsn in 1..=300u64 {
                let roll = next();
                let slot = roll % rows.len() as u64;
                let at = slot as usize;
                let session = SessionId((roll >> 16) % 3);
                let kind = kinds[((roll >> 20) % 3) as usize];
                let resident_budget = applied[0]
                    + rows
                        .iter()
                        .filter(|row| matches!(row, Row::Absent(_)))
                        .count() as u32;
                let (record, counted) = match (rows[at], (roll >> 4) % 6) {
                    (Row::Absent(version), _) => {
                        let mut enc = encode_of(memory(slot, version), STATS_OWNER, stats_scope());
                        enc.request_id = stats_request(lsn);
                        enc.session_id = session;
                        enc.kind = kind;
                        enc.created_at_unix_nanos = TS + ((roll >> 24) % 2) * 86_400_000_000_000;
                        rows[at] = Row::Live(version);
                        (Ok(WalPayload::Encode(enc)), 0)
                    }
                    (Row::Live(version) | Row::Forgotten(version), 0) => (
                        Ok(WalPayload::UpdateKind(UpdateKindPayload {
                            memory_id: memory(slot, version),
                            new_kind: kind,
                        })),
                        1,
                    ),
                    (Row::Live(version) | Row::Forgotten(version), 1) => (
                        Ok(WalPayload::UpdateSession(UpdateSessionPayload {
                            memory_id: memory(slot, version),
                            new_session_id: session,
                        })),
                        2,
                    ),
                    (Row::Live(version), _) => {
                        let mode = if (roll >> 8) % 2 == 0 {
                            ForgetMode::Soft
                        } else {
                            ForgetMode::Hard
                        };
                        let mut forget =
                            forget_payload(memory(slot, version), 0, mode, STATS_OWNER);
                        forget.request_id = stats_request(lsn);
                        rows[at] = Row::Forgotten(version);
                        (
                            Err(SpaceTransactionOperation::forget(forget, [3; 32], TS + lsn)
                                .unwrap()),
                            3,
                        )
                    }
                    (Row::Forgotten(version), operation)
                        if matches!(operation, 2 | 3) || resident_budget >= memory_budget =>
                    {
                        let mut restore = restore_payload(memory(slot, version), 0, STATS_OWNER);
                        restore.request_id = stats_request(lsn);
                        (
                            Err(
                                SpaceTransactionOperation::restore(restore, [4; 32], TS + lsn)
                                    .unwrap(),
                            ),
                            4,
                        )
                    }
                    (Row::Forgotten(version), _) => {
                        rows[at] = Row::Absent(version + 1);
                        (
                            Ok(WalPayload::Reclaim(ReclaimPayload {
                                slot_id: slot,
                                old_version: version,
                                new_version: version + 1,
                                memory_id: memory(slot, version),
                                at_unix_nanos: TS + lsn,
                            })),
                            5,
                        )
                    }
                };
                match record {
                    Ok(WalPayload::Encode(body)) => {
                        let at = body.created_at_unix_nanos;
                        lifecycle_encode(&db, &pin, active, lsn, at, body);
                        Ok(())
                    }
                    Ok(record) => db.apply(lsn, TS + lsn, &record),
                    Err(member) => {
                        let group = lifecycle_group(&pin, lsn, TS + lsn, member);
                        pin.commit_space_transaction_without_keys(
                            &db,
                            stats_scope().namespace(),
                            active,
                            Lsn(lsn),
                            &group,
                        )
                        .map(|_| ())
                    }
                }
                .unwrap_or_else(|e| panic!("seed {seed:#x} lsn {lsn}: {e:?}"));
                applied[counted] += 1;
                if let (4, Row::Forgotten(version)) = (counted, rows[at]) {
                    let live = db
                        .read_txn()
                        .unwrap()
                        .open_table(MEMORIES_TABLE)
                        .unwrap()
                        .get(&memory(slot, version).to_be_bytes())
                        .unwrap()
                        .is_some_and(|row| row.value().is_active());
                    if live {
                        rows[at] = Row::Live(version);
                    }
                }
                assert_stats_match_recount(&db, &format!("seed {seed:#x} lsn {lsn}"));
            }
            assert!(
                applied.iter().all(|&n| n >= 5),
                "seed {seed:#x}: every record kind replays, got {applied:?}"
            );
        }
    }

    // ---------- Checkpoint pairing ----------

    #[test]
    fn checkpoint_end_writes_meta_row() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        db.apply(
            1,
            TS,
            &WalPayload::CheckpointBegin(CheckpointBeginPayload {
                checkpoint_id: 7,
                started_at_unix_nanos: TS,
            }),
        )
        .unwrap();
        db.apply(
            2,
            TS + 5000,
            &WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id: 7,
                durable_lsn: 1,
                arena_capacity: 1024,
            }),
        )
        .unwrap();

        assert_eq!(db.durable_lsn(), 1);

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(CHECKPOINTS_TABLE)
            .unwrap()
            .get(&7u64)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.checkpoint_id, 7);
        assert_eq!(m.durable_lsn, 1);
        assert_eq!(m.started_at_unix_nanos, TS);
        assert_eq!(m.completed_at_unix_nanos, TS + 5000);
    }

    #[test]
    fn checkpoint_end_without_begin_uses_zero_started_at() {
        // E.g. recovery restarts after a crash that landed between
        // BEGIN and END; the BEGIN was applied before the crash, but
        // in-flight checkpoint start time is in-memory only and didn't
        // survive.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        db.apply(
            1,
            TS + 5000,
            &WalPayload::CheckpointEnd(CheckpointEndPayload {
                checkpoint_id: 9,
                durable_lsn: 50,
                arena_capacity: 1024,
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let m = rtxn
            .open_table(CHECKPOINTS_TABLE)
            .unwrap()
            .get(&9u64)
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(m.started_at_unix_nanos, 0);
        assert_eq!(m.completed_at_unix_nanos, TS + 5000);
        assert_eq!(m.durable_lsn, 50);
    }

    // ---------- Txn no-ops ----------

    #[test]
    fn txn_records_are_noops_except_next_lsn() {
        use brain_core::TxnId;
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let mut tid_bytes = [0u8; 16];
        tid_bytes[15] = 0x55;
        let txn_id = TxnId::from(tid_bytes);
        db.apply(
            1,
            TS,
            &WalPayload::TxnBegin(TxnBeginPayload {
                txn_id,
                expected_record_count: 2,
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        // memories table is materialized at MetadataDb::open but empty
        // (no domain writes happened).
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        assert_eq!(t.iter().unwrap().count(), 0);
        // next_lsn should be 2.
        assert_eq!(
            rtxn.open_table(NEXT_LSN_TABLE)
                .unwrap()
                .get(&())
                .unwrap()
                .unwrap()
                .value(),
            2
        );
    }

    // ---------- next_lsn tracking ----------

    #[test]
    fn next_lsn_tracks_max_seen() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let p = sample_encode(1, 1);
        // Apply LSNs out of monotonic order: 3, 5, 4, 7, 6.
        for lsn in [3u64, 5, 4, 7, 6] {
            db.apply(lsn, TS + lsn, &WalPayload::Encode(p.clone()))
                .unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        let v = rtxn
            .open_table(NEXT_LSN_TABLE)
            .unwrap()
            .get(&())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(v, 8);
    }

    // ---------- RelationLink / Supersede / Tombstone ----------

    use brain_core::{EntityId, RelationId, RelationTypeId};
    use brain_storage::wal::payload::{
        RelationLinkPayload, RelationSupersedePayload, RelationTombstonePayload,
    };

    fn ent(byte: u8) -> EntityId {
        let mut b = [0u8; 16];
        b[15] = byte;
        EntityId::from(b)
    }

    fn relid(byte: u8) -> RelationId {
        let mut b = [0u8; 16];
        b[0] = 0xA0;
        b[15] = byte;
        RelationId::from(b)
    }

    /// Register the endpoints and the relation type a `RelationLink` replay
    /// reads, then return the interned type id.
    fn seed_relation_prereqs(
        db: &MetadataDb,
        endpoints: &[u8],
        is_symmetric: bool,
    ) -> RelationTypeId {
        let ids: Vec<brain_core::EntityId> = endpoints.iter().copied().map(ent).collect();
        super::relation_prereqs::register(
            db,
            crate::tables::scope::RowScope::from_bytes(5, <[u8; 16]>::from(aid(1))),
            "recovery",
            "knows",
            brain_core::Cardinality::ManyToMany,
            is_symmetric,
            &ids,
        )
    }

    fn sample_relation_link(
        rid_byte: u8,
        from: u8,
        to: u8,
        ty: RelationTypeId,
    ) -> RelationLinkPayload {
        RelationLinkPayload {
            relation_id: relid(rid_byte),
            from: brain_core::NodeRef::Entity(ent(from)),
            to: brain_core::NodeRef::Entity(ent(to)),
            relation_type_id: ty,
            chain_root: relid(rid_byte),
            confidence: 0.92,
            polarity: brain_core::nodes::assertion::Polarity::Affirmed,
            modality: brain_core::nodes::assertion::Modality::Actual,
            valid_from_unix_nanos: Some(TS),
            valid_to_unix_nanos: None,
            supersedes: None,
            evidence: vec![mid(50, 1), mid(51, 1)],
            extractor_id: 7,
            is_symmetric: false,
            sealed_properties: Vec::new(),
            subject: None,
            extracted_at_unix_nanos: TS,
            space_id: aid(1),
            namespace_id: brain_core::NamespaceId::from(5),
            session_id: brain_core::SessionId::from(31),
            relation_type_intern_hint: None,
        }
    }

    #[test]
    fn relation_link_writes_unified_edge_plus_sidecar_plus_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3], false);
        let p = sample_relation_link(1, 2, 3, ty);
        let rid_bytes = p.relation_id.to_bytes();
        db.apply(1, TS, &WalPayload::RelationLink(p.clone()))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        // Unified edge row.
        let edges = rtxn.open_table(EDGES_TABLE).unwrap();
        let edge_count = edges.iter().unwrap().count();
        assert_eq!(edge_count, 1, "asymmetric typed relation: one edge row");
        let reverse = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        assert_eq!(reverse.iter().unwrap().count(), 1);

        // Sidecar.
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let meta = sidecar.get(&rid_bytes).unwrap().unwrap().value();
        assert_eq!(meta.relation_type_id, ty.raw());
        // The owning namespace rides the RelationLink WAL payload, so the
        // recovered sidecar carries the real tenant (sample uses ns 5),
        // never the SYSTEM fallback.
        assert_eq!(meta.namespace_id, 5);
        // The per-utterance session rides the RelationLink WAL payload, so
        // the recovered sidecar carries it (sample uses session 31).
        assert_eq!(meta.session_id, 31);
        assert!((meta.confidence - 0.92).abs() < 1e-6);
        assert_eq!(meta.is_current, 1);
        assert_eq!(meta.tombstoned, 0);
        assert_eq!(meta.evidence_inline.len(), 2);

        // Evidence reverse index — one row per evidence memory.
        let by_ev = rtxn.open_table(RELATION_BY_EVIDENCE_TABLE).unwrap();
        assert_eq!(by_ev.iter().unwrap().count(), 2);
    }

    #[test]
    fn relation_link_symmetric_mirrors_unified_edge() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        // A relation's symmetry is the one its relation type declares.
        let ty = seed_relation_prereqs(&db, &[7, 9], true);
        let p = sample_relation_link(5, 7, 9, ty);
        db.apply(1, TS, &WalPayload::RelationLink(p.clone()))
            .unwrap();

        let rtxn = db.read_txn().unwrap();
        let edges = rtxn.open_table(EDGES_TABLE).unwrap();
        // Symmetric typed: two rows (forward + mirror) in EDGES_TABLE.
        // The mirror is written explicitly by relation_ops/sink so the
        // `is_symmetric` bit stays sidecar-local.
        assert_eq!(edges.iter().unwrap().count(), 2);
    }

    #[test]
    fn relation_supersede_flips_old_and_inserts_new() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3], false);
        let old = sample_relation_link(1, 2, 3, ty);
        let old_id = old.relation_id;
        db.apply(1, TS, &WalPayload::RelationLink(old.clone()))
            .unwrap();

        // An explicit supersede keeps the retired relation's endpoints.
        let mut new_p = sample_relation_link(2, 2, 3, ty);
        new_p.extracted_at_unix_nanos = TS + 1_000;
        new_p.supersedes = Some(old_id);
        new_p.chain_root = old_id;
        let new_id = new_p.relation_id;
        db.apply(
            2,
            TS + 1_000,
            &WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: old_id,
                new: new_p,
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let old_meta = sidecar.get(&old_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(old_meta.is_current, 0);
        assert_eq!(old_meta.superseded_by_bytes, Some(new_id.to_bytes()));
        assert_eq!(old_meta.valid_to_unix_nanos, Some(TS + 1_000));

        let new_meta = sidecar.get(&new_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(new_meta.is_current, 1);
        assert_eq!(new_meta.supersedes_bytes, Some(old_id.to_bytes()));
        assert_eq!(new_meta.chain_root_bytes, old_id.to_bytes());
        assert_eq!(new_meta.version, 2);
    }

    #[test]
    fn relation_tombstone_flips_sidecar_bits_but_keeps_edge() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3], false);
        let p = sample_relation_link(1, 2, 3, ty);
        let rid_bytes = p.relation_id.to_bytes();
        db.apply(1, TS, &WalPayload::RelationLink(p.clone()))
            .unwrap();

        db.apply(
            2,
            TS + 2_000,
            &WalPayload::RelationTombstone(RelationTombstonePayload {
                relation_id: p.relation_id,
                reason: "test".into(),
                at_unix_nanos: TS + 2_000,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(5),
            }),
        )
        .unwrap();

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        let meta = sidecar.get(&rid_bytes).unwrap().unwrap().value();
        assert_eq!(meta.tombstoned, 1);
        assert_eq!(meta.tombstoned_at_unix_nanos, Some(TS + 2_000));
        assert_eq!(meta.is_current, 0);

        // The edge row stays — tombstone is a sidecar property.
        let edges = rtxn.open_table(EDGES_TABLE).unwrap();
        assert_eq!(edges.iter().unwrap().count(), 1);
    }

    #[test]
    fn relation_tombstone_for_missing_sidecar_is_skipped_not_fatal() {
        // A tombstone naming a relation the write path refused writes
        // nothing and does not fail the boot. The record is journalled
        // before the apply rules on it, so refusing to come up here would
        // retire the shard on every boot over a request the API answered
        // correctly.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        // RELATION_METADATA_TABLE is created lazily on first write.
        // Seed an unrelated relation so the table exists, then issue
        // a tombstone against an id we never wrote.
        let ty = seed_relation_prereqs(&db, &[2, 3], false);
        let live = sample_relation_link(1, 2, 3, ty);
        let live_id = live.relation_id;
        db.apply(1, TS, &WalPayload::RelationLink(live)).unwrap();

        db.apply(
            2,
            TS + 1,
            &WalPayload::RelationTombstone(RelationTombstonePayload {
                relation_id: relid(99),
                reason: "ghost".into(),
                at_unix_nanos: TS + 1,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(5),
            }),
        )
        .expect("a refused tombstone must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert!(
            sidecar.get(&relid(99).to_bytes()).unwrap().is_none(),
            "replay must not invent a row for the relation the write path refused",
        );
        let live_meta = sidecar.get(&live_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(
            live_meta.tombstoned, 0,
            "and must not retire some other relation instead",
        );
        assert_eq!(live_meta.is_current, 1);
    }

    #[test]
    fn relation_tombstone_keeps_the_timestamp_of_the_tombstone_that_retired_it() {
        // Replay converges on the live path's idempotency: a second
        // tombstone over an already-retired relation leaves the first
        // tombstone's timestamp in place.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3], false);
        let p = sample_relation_link(1, 2, 3, ty);
        let rid = p.relation_id;
        db.apply(1, TS, &WalPayload::RelationLink(p)).unwrap();

        for (lsn, at) in [(2u64, TS + 2_000), (3, TS + 9_000)] {
            db.apply(
                lsn,
                at,
                &WalPayload::RelationTombstone(RelationTombstonePayload {
                    relation_id: rid,
                    reason: "stale".into(),
                    at_unix_nanos: at,
                    space_id: aid(1),
                    namespace_id: brain_core::NamespaceId::from(5),
                }),
            )
            .unwrap();
        }

        let rtxn = db.read_txn().unwrap();
        let meta = rtxn
            .open_table(RELATION_METADATA_TABLE)
            .unwrap()
            .get(&rid.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(meta.tombstoned, 1);
        assert_eq!(meta.tombstoned_at_unix_nanos, Some(TS + 2_000));
    }

    #[test]
    fn relation_supersede_for_missing_sidecar_is_skipped_not_fatal() {
        // The retired row was never created — the write path refused the
        // supersession. Replay writes neither row and the boot completes.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3, 4], false);
        // Seed one live relation so the sidecar table exists.
        db.apply(
            1,
            TS,
            &WalPayload::RelationLink(sample_relation_link(1, 2, 3, ty)),
        )
        .unwrap();

        let mut new_p = sample_relation_link(7, 2, 4, ty);
        new_p.supersedes = Some(relid(99));
        new_p.chain_root = relid(99);
        let new_id = new_p.relation_id;

        db.apply(
            2,
            TS + 1,
            &WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: relid(99),
                new: new_p,
            }),
        )
        .expect("a refused supersede must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert!(
            sidecar.get(&new_id.to_bytes()).unwrap().is_none(),
            "replay must not insert the replacement the write path refused",
        );
        assert!(sidecar.get(&relid(99).to_bytes()).unwrap().is_none());
    }

    #[test]
    fn relation_supersede_over_a_tombstoned_row_is_skipped_not_fatal() {
        // The live path refuses a supersession of a tombstoned relation.
        // Replay refuses it the same way instead of resurrecting the chain.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3, 4], false);
        let old = sample_relation_link(1, 2, 3, ty);
        let old_id = old.relation_id;
        db.apply(1, TS, &WalPayload::RelationLink(old)).unwrap();
        db.apply(
            2,
            TS + 1,
            &WalPayload::RelationTombstone(RelationTombstonePayload {
                relation_id: old_id,
                reason: "stale".into(),
                at_unix_nanos: TS + 1,
                space_id: aid(1),
                namespace_id: brain_core::NamespaceId::from(5),
            }),
        )
        .unwrap();

        let mut new_p = sample_relation_link(8, 2, 4, ty);
        new_p.supersedes = Some(old_id);
        new_p.chain_root = old_id;
        let new_id = new_p.relation_id;
        db.apply(
            3,
            TS + 2,
            &WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: old_id,
                new: new_p,
            }),
        )
        .expect("a refused supersede must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert!(
            sidecar.get(&new_id.to_bytes()).unwrap().is_none(),
            "replay must not insert the replacement the write path refused",
        );
        let old_meta = sidecar.get(&old_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(old_meta.tombstoned, 1);
        assert_eq!(
            old_meta.superseded_by_bytes, None,
            "the tombstoned row keeps no successor",
        );
    }

    #[test]
    fn relation_supersede_from_a_foreign_scope_is_skipped_not_fatal() {
        // The replacement payload carries the scope the write ran under, so
        // replay re-runs the tenant wall: a supersession of a row another
        // tenant owns writes nothing.
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir))
            .unwrap()
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        let ty = seed_relation_prereqs(&db, &[2, 3, 4], false);
        let old = sample_relation_link(1, 2, 3, ty);
        let old_id = old.relation_id;
        db.apply(1, TS, &WalPayload::RelationLink(old)).unwrap();

        let mut new_p = sample_relation_link(9, 2, 4, ty);
        new_p.namespace_id = brain_core::NamespaceId::from(6);
        new_p.supersedes = Some(old_id);
        new_p.chain_root = old_id;
        let new_id = new_p.relation_id;
        db.apply(
            2,
            TS + 1,
            &WalPayload::RelationSupersede(RelationSupersedePayload {
                old_relation_id: old_id,
                new: new_p,
            }),
        )
        .expect("a refused supersede must not fail the boot");

        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert!(sidecar.get(&new_id.to_bytes()).unwrap().is_none());
        let old_meta = sidecar.get(&old_id.to_bytes()).unwrap().unwrap().value();
        assert_eq!(old_meta.is_current, 1, "the owner's row is untouched");
        assert_eq!(old_meta.superseded_by_bytes, None);
    }

    // -----------------------------------------------------------------
    // Entity fixtures.
    //
    // An entity is created BY a mention: the identity row carries only
    // the name tag, and the spelling is sealed under the writing
    // subject's data key. A fixture needs a key source and a
    // contributing subject even when all it wants is for an entity to
    // exist.
}
