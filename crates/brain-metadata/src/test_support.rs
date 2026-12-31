//! Resident memory fixtures shared by metadata unit and integration tests.

use crate::space_stats::{record_transition, SpaceStatsError, StatsBudget, StatsImage};
use crate::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemoryScopeIndexError, MEMORIES_TABLE,
};
use crate::RowScope;
use brain_core::{MemoryId, MemoryKind, SessionId, TrustTier};
use redb::{ReadableTable, WriteTransaction};

/// Publishes graph fixture mutations as one WAL member at the next WAL
/// position, the shape a replayed graph member has.
pub struct FixtureGraphWrite<'db> {
    keys: FixtureKeys<'db>,
    txn: crate::space_stats::StatementWriteTransaction,
    scope: RowScope,
    at: u64,
}

/// The keys a fixture graph write publishes under.
enum FixtureKeys<'db> {
    /// The store's own keys for the scope, else the fixture entity keys.
    Store(&'db crate::MetadataDb),
    /// The keys a bare store's fixture holds.
    Given(&'db dyn crate::SubjectDataKeys),
}

/// The WAL position a fixture record for `scope` takes, as the shard's log
/// would assign it: the first after every position the store has applied.
pub fn next_wal_position(db: &crate::MetadataDb, scope: RowScope) -> brain_storage::wal::Lsn {
    db.statement_write_txn()
        .expect("fixture position transaction")
        .next_fixture_position(scope)
        .expect("fixture WAL position")
}

/// [`next_wal_position`] as the receipt a WAL sink answers for a synced
/// record: a fixture stands in for the shard's log.
pub fn durable_wal_position(
    db: &crate::MetadataDb,
    scope: RowScope,
) -> brain_storage::wal::DurableLsn {
    brain_storage::wal::DurableLsn::fixture(next_wal_position(db, scope))
}

/// Rotate `custody`'s space key as the shard's writer does — stage it, log
/// its record at the next WAL position and apply it — with the fixture
/// standing in for the shard's log.
///
/// # Errors
/// As [`crate::entity::rotation::LoggedSpaceKeyRotation::apply`].
pub fn rotate_space_key(
    db: &crate::MetadataDb,
    custody: &dyn crate::entity::rotation::SpaceKeyCustody,
    at: u64,
) -> Result<crate::entity::rotation::RotationApplied, crate::entity::rotation::SpaceKeyRotationError>
{
    let staged = crate::entity::rotation::StagedSpaceKeyRotation::stage(custody)?;
    staged
        .logged(durable_wal_position(db, custody.scope()), at)
        .apply(db, custody)
}

impl<'db> FixtureGraphWrite<'db> {
    pub fn begin(db: &'db crate::MetadataDb, scope: RowScope, at: u64) -> Self {
        let txn = db.statement_write_txn().expect("begin fixture graph write");
        Self::enrolled(FixtureKeys::Store(db), txn, scope, at)
    }

    /// [`Self::begin`] over a bare records store whose fixture holds `keys`.
    pub fn begin_bare(
        db: &redb::Database,
        keys: &'db dyn crate::SubjectDataKeys,
        scope: RowScope,
        at: u64,
    ) -> Self {
        let txn =
            crate::StatementWriteTransaction::begin(db, None).expect("begin fixture graph write");
        Self::enrolled(FixtureKeys::Given(keys), txn, scope, at)
    }

    fn enrolled(
        keys: FixtureKeys<'db>,
        txn: crate::space_stats::StatementWriteTransaction,
        scope: RowScope,
        at: u64,
    ) -> Self {
        txn.begin_fixture_graph(scope);
        Self {
            keys,
            txn,
            scope,
            at,
        }
    }

    pub fn publish(self) {
        match self.keys {
            FixtureKeys::Store(db) => {
                let fallback = crate::tables::entity_mention::fixture_entity_keys();
                let held = db.entity_keys(self.scope).ok();
                let keys = held
                    .as_deref()
                    .map_or(&fallback as &dyn crate::SubjectDataKeys, |keys| {
                        keys as &dyn crate::SubjectDataKeys
                    });
                self.txn.commit_fixture_graph(self.scope, self.at, keys);
            }
            FixtureKeys::Given(keys) => self.txn.commit_fixture_graph(self.scope, self.at, keys),
        }
    }

    /// Store `row` as its memory's head; publishing records its lifecycle
    /// (current, superseded, forgotten, hard-forgotten) as its version.
    pub fn write_memory_head(&self, row: &MemoryMetadata) {
        crate::tables::memory::MemoryVersion::write_head(
            &self.txn,
            &mut self.txn.open_table(MEMORIES_TABLE).expect("memories table"),
            row,
        )
        .expect("memory head");
    }

    /// Store `row` as relation `id`'s head; publishing records its lifecycle
    /// as its version.
    pub fn write_relation_head(
        &self,
        id: brain_core::RelationId,
        row: &crate::tables::relation::RelationMetadata,
    ) {
        self.txn
            .open_table(crate::tables::relation::RELATION_METADATA_TABLE)
            .expect("relation table")
            .insert(id.to_bytes(), row)
            .expect("relation head");
        crate::snapshot::GraphVersionEdits::track(
            &self.txn,
            self.scope,
            crate::VersionRow::Relation(id),
        )
        .expect("track fixture relation");
    }

    pub fn track_memory(&self, id: MemoryId) {
        crate::snapshot::GraphVersionEdits::track(
            &self.txn,
            self.scope,
            crate::VersionRow::Memory(id),
        )
        .expect("track fixture source memory");
    }
}

impl std::ops::Deref for FixtureGraphWrite<'_> {
    type Target = crate::space_stats::StatementWriteTransaction;

    fn deref(&self) -> &Self::Target {
        &self.txn
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ResidentMemoryError {
    #[error(transparent)]
    Table(#[from] redb::TableError),
    #[error(transparent)]
    Storage(#[from] redb::StorageError),
    #[error(transparent)]
    ScopeIndex(#[from] MemoryScopeIndexError),
    #[error(transparent)]
    Stats(#[from] SpaceStatsError),
    #[error("memory {id:?} is resident in {resident:?}, requested {requested:?}")]
    ScopeMismatch {
        id: MemoryId,
        resident: RowScope,
        requested: RowScope,
    },
}

/// Establish a memory row, its space stats and its scope membership in the
/// caller's transaction.
/// Repeated citations preserve the resident row; another scope is refused.
pub fn write_memory(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: MemoryId,
) -> Result<MemoryId, ResidentMemoryError> {
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE)?;
        let resident = memories.get(&id.to_be_bytes())?.map(|row| row.value());
        if let Some(row) = resident {
            let resident = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
            if resident != scope {
                return Err(ResidentMemoryError::ScopeMismatch {
                    id,
                    resident,
                    requested: scope,
                });
            }
        } else {
            let row = MemoryMetadata::new_active(
                id,
                scope.namespace(),
                scope.space(),
                SessionId::NONE,
                id.slot(),
                id.version(),
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                1_700_000_000_000_000_000,
            );
            let image = StatsImage::of(&row);
            memories.insert(&id.to_be_bytes(), row)?;
            drop(memories);
            let _work = record_transition(wtxn, &StatsBudget::PER_SPACE, None, Some(image))?;
        }
    }
    memory_scope_index_put(
        wtxn,
        scope.namespace_id,
        scope.space_id_bytes,
        id.to_be_bytes(),
    )?;
    Ok(id)
}

/// Admit the memory `id` of `scope` as member `member` of a write at the WAL
/// position the store assigns next, which `txn` takes, with its stage
/// obligations outstanding, so the write stays pending until it settles.
/// Answers that position.
#[cfg(target_os = "linux")]
pub fn admit_pending_write_at_next_position(
    txn: &crate::StatementWriteTransaction,
    scope: RowScope,
    id: MemoryId,
    member: u32,
) -> brain_storage::wal::Lsn {
    let lsn = txn
        .next_fixture_position(scope)
        .expect("fixture WAL position");
    crate::space_derivation::admit_memory_write(txn, id, lsn, member, 0, false)
        .expect("pending write");
    assert_eq!(txn.take_fixture_position(scope), lsn);
    lsn
}

/// Record the resident memory `id` as hard-forgotten the way a hard FORGET's
/// apply does: its row carries the flag and its journal entries are redacted.
/// The settlement journal lists it as erased only while one of its writes
/// still has outstanding settlement obligations; only then does an entry
/// journaled afterwards name no memory.
pub fn hard_forget_memory(wtxn: &WriteTransaction, id: MemoryId) {
    let mut memories = wtxn.open_table(MEMORIES_TABLE).expect("memories table");
    let mut row = memories
        .get(id.to_be_bytes())
        .expect("memory row")
        .expect("memory is resident")
        .value();
    row.set_flag(crate::tables::memory::flags::HARD_FORGOTTEN, true);
    memories.insert(id.to_be_bytes(), &row).expect("memory row");
    drop(memories);
    crate::space_settlement::erase_memory_from_journal(wtxn, id).expect("journal erasure");
}

/// Store `text` as the source text of the resident memory `id`, sealed under
/// the fixture entity keys, so a citation of the memory can be resolved.
pub fn write_memory_text(wtxn: &WriteTransaction, id: MemoryId, text: &str) {
    let mut memories = wtxn.open_table(MEMORIES_TABLE).expect("memories table");
    let mut row = memories
        .get(id.to_be_bytes())
        .expect("memory row")
        .expect("memory is resident")
        .value();
    row.text_size = u32::try_from(text.len()).expect("fixture text fits a memory");
    memories.insert(id.to_be_bytes(), &row).expect("memory row");
    drop(memories);
    crate::tables::memory_payload::put_text_self_scoped(
        wtxn,
        Some(&crate::tables::entity_mention::fixture_entity_keys()),
        id,
        text.as_bytes(),
    )
    .expect("memory text");
}

/// Register a fixture's own entity declaration in its test namespace.
pub fn fixture_entity_type(
    txn: &redb::WriteTransaction,
    namespace: u32,
    name: &str,
) -> brain_core::EntityTypeId {
    crate::entity_type_intern(txn, crate::TypeScope::base(namespace), name, Vec::new(), 0)
        .expect("register fixture entity type")
}

/// The entity types a fixture namespace declares, in registration order.
/// The system schema declares no entity type, so on a store holding no other
/// type `Person` takes [`brain_core::EntityType::PERSON_ID`] and the rest
/// follow in this order.
pub const FIXTURE_ENTITY_TYPES: [&str; 6] = [
    "Person",
    "Organization",
    "Project",
    "Event",
    "Place",
    "Concept",
];

/// Register every [`FIXTURE_ENTITY_TYPES`] entry in `namespace` and answer
/// their ids in the same order. Registering again answers the same ids.
pub fn fixture_entity_types(
    txn: &redb::WriteTransaction,
    namespace: u32,
) -> [brain_core::EntityTypeId; 6] {
    FIXTURE_ENTITY_TYPES.map(|name| fixture_entity_type(txn, namespace, name))
}

/// Open the store at `path` with [`FIXTURE_ENTITY_TYPES`] registered in
/// `namespace`, as a fixture whose entities use those types needs it, and with
/// [`crate::tables::entity_mention::fixture_entity_keys`] attached, so every
/// record it publishes or replays carries its custody binding.
pub fn open_fixture_store(path: impl AsRef<std::path::Path>, namespace: u32) -> crate::MetadataDb {
    open_unkeyed_fixture_store(path, namespace).with_entity_keys(std::sync::Arc::new(
        crate::tables::entity_mention::fixture_entity_keys(),
    ))
}

/// Open the store at `path` with [`FIXTURE_ENTITY_TYPES`] registered in
/// `namespace` and no key source attached: it opens no sealed payload and
/// publishes no record, the position of a store whose key was destroyed.
pub fn open_unkeyed_fixture_store(
    path: impl AsRef<std::path::Path>,
    namespace: u32,
) -> crate::MetadataDb {
    let db = crate::MetadataDb::open(path).expect("open fixture store");
    declare_fixture_entity_types(db.db(), namespace);
    db
}

/// The namespace a fixture registers [`FIXTURE_ENTITY_TYPES`] in when its
/// entities name those types by id alone. No interned namespace takes this id,
/// so a schema the fixture uploads under its own namespace never collides
/// with them.
pub const FIXTURE_TYPE_NAMESPACE: u32 = u32::MAX;

/// Register [`FIXTURE_ENTITY_TYPES`] in `namespace` in their own committed
/// transaction. On a store holding no other entity type the ids follow
/// [`FIXTURE_ENTITY_TYPES`] from [`brain_core::EntityType::PERSON_ID`].
pub fn declare_fixture_entity_types(
    db: &redb::Database,
    namespace: u32,
) -> [brain_core::EntityTypeId; 6] {
    let txn = db.begin_write().expect("fixture vocabulary transaction");
    let ids = fixture_entity_types(&txn, namespace);
    txn.commit().expect("commit fixture vocabulary");
    ids
}

/// A memory's write-time assertion as a fixture states it: one actual,
/// single-occurrence `kind` claim over the memory's whole text, with an open
/// predicate named `predicate` and `polarity`.
pub struct FixtureAssertion<'a> {
    pub predicate: &'a str,
    pub kind: brain_core::nodes::AssertionKind,
    pub polarity: brain_core::nodes::Polarity,
    /// The statement this assertion projected, when the fixture's claim is
    /// one the derivation owner wrote from it.
    pub projects: Option<brain_core::StatementId>,
}

/// File `assertion` as resident memory `memory`'s admitted write-time
/// assertion set over its whole `text` at the WAL position the store assigns
/// next, which it takes.
pub fn file_fixture_assertion(
    db: &crate::MetadataDb,
    keys: &dyn crate::SubjectDataKeys,
    identity: brain_storage::SpaceIdentity,
    memory: brain_core::MemoryId,
    text: &str,
    assertion: &FixtureAssertion<'_>,
) {
    let txn = db
        .statement_write_txn()
        .expect("fixture assertion transaction");
    let position = txn.take_fixture_position(RowScope::new(memory.namespace(), identity.space()));
    put_fixture_assertion(
        &txn,
        keys,
        identity,
        memory,
        text,
        assertion,
        position.raw(),
    );
    txn.commit().expect("commit fixture assertion");
}

/// Admit `assertion` as resident memory `memory`'s write-time assertion set
/// in the exact space `identity`: derived from the memory's encoded revision,
/// sealed under `keys` for the memory's subject and filed at `lsn`, as the
/// derivation owner files an admitted set.
fn put_fixture_assertion(
    txn: &crate::StatementWriteTransaction,
    keys: &dyn crate::SubjectDataKeys,
    identity: brain_storage::SpaceIdentity,
    memory: brain_core::MemoryId,
    text: &str,
    assertion: &FixtureAssertion<'_>,
    lsn: u64,
) {
    use brain_core::nodes::assertion_derivation::{
        AdmissionDisposition, AdmitReceiptRow, AdmitRows, AssertionSetRows, ComposeDisposition,
        ComposeReceiptRow, ComposeRows, DerivationGeneration, DerivationKey, DerivationReceipt,
        DetectFindings, SchemaGenerationId, StageState,
    };
    use brain_core::nodes::{
        Assertion, AssertionParts, AssertionPredicate, Citation, CitedValue, Fallback, Modality,
        PredicateResolution, Recurrence, Role, Value,
    };
    use brain_core::time::Span;

    let mut row = txn
        .open_table(MEMORIES_TABLE)
        .expect("memories table")
        .get(memory.to_be_bytes())
        .expect("memory row")
        .expect("the asserting memory is resident")
        .value();
    // An assertion set derives from an encoded revision; a row seeded without
    // one is stamped as encoded at the set's record LSN.
    if row.encoded_at_lsn == 0 {
        row.encoded_at_lsn = lsn;
        txn.open_table(MEMORIES_TABLE)
            .expect("memories table")
            .insert(memory.to_be_bytes(), &row)
            .expect("stamp the encoded revision");
    }
    let subject = row.subject();
    let key = DerivationKey::new(memory, DerivationGeneration::new(1).expect("generation"))
        .expect("derivation key");
    let id = key.assertion_id(1);
    let span = Span::new(
        0,
        u32::try_from(text.len()).expect("fixture text fits a span"),
    )
    .expect("whole-text span");
    let schema = SchemaGenerationId::from_bytes([0x5E; 32]);
    let admitted = Assertion::new(
        AssertionParts {
            id: id.ordinal(),
            text: text.into(),
            span,
            predicate: Some(
                AssertionPredicate::new(
                    assertion.predicate.into(),
                    assertion.predicate.into(),
                    None,
                    None,
                    "en".into(),
                    PredicateResolution::Open,
                    text,
                )
                .expect("fixture predicate"),
            ),
            kind: assertion.kind,
            roles: vec![Role::Content {
                value: CitedValue {
                    value: Value::Literal(text.into()),
                    citation: Citation::Span(span),
                    schema_role: None,
                    reference: None,
                },
                question: None,
            }],
            circumstances: Vec::new(),
            polarity: assertion.polarity,
            modality: Modality::Actual,
            recurrence: Recurrence::Single,
            property: None,
            attribution: Vec::new(),
            links: Vec::new(),
            nested: false,
            schema_generation: schema,
            fallback: Fallback::Open,
        },
        text,
    )
    .expect("fixture assertion");
    let receipt = DerivationReceipt::new(
        StageState::Completed(DetectFindings::new(Vec::new()).expect("findings")),
        StageState::Completed(
            ComposeRows::new(
                Vec::new(),
                Vec::new(),
                vec![ComposeReceiptRow {
                    ordinal: id.ordinal(),
                    outcome: ComposeDisposition::Decoded,
                }],
            )
            .expect("compose rows"),
        ),
        StageState::Completed(
            AdmitRows::new(
                vec![AdmitReceiptRow {
                    ordinal: id.ordinal(),
                    disposition: AdmissionDisposition::Admitted(id),
                }],
                Vec::new(),
                Vec::new(),
            )
            .expect("admit rows"),
        ),
    )
    .expect("receipt");
    let set = AssertionSetRows::new(key, row.encoded_at_lsn, schema, vec![admitted], receipt)
        .expect("assertion set");
    crate::SpaceAssertionTable::for_generation(identity, memory.namespace(), keys)
        .put(txn, &set, subject, brain_storage::wal::Lsn(lsn))
        .expect("file the assertion set");
    if let Some(statement) = assertion.projects {
        let row = set
            .rows()
            .next()
            .expect("the set holds the fixture assertion");
        let time =
            crate::space_occurrence::EventPostingTime::new(row, None).expect("timeless posting");
        crate::AssertionProjection::Statement(statement)
            .record(txn, memory, time, lsn)
            .expect("record the statement projection");
    }
}

/// A graph of two nodes and an edge each way between them: an entity and a
/// memory node, a relation edge carrying an event time, polarity and modality,
/// and a similarity edge carrying none. Every id is a distinct 16-byte value a
/// stored artifact section must keep intact.
pub fn graph_with_nodes_and_edges() -> brain_protocol::envelope::response::EncodeStageGraph {
    use brain_core::nodes::assertion::{Modality, Polarity};
    use brain_protocol::envelope::response::{EncodeGraphEdge, EncodeGraphNode, EncodeStageGraph};
    EncodeStageGraph {
        nodes: vec![
            EncodeGraphNode {
                id: [0xA1; 16],
                name: Some("Northgate Credit Union".into()),
                kind: "entity".into(),
                type_qname: "acme:Organization".into(),
            },
            EncodeGraphNode {
                id: [0xB2; 16],
                name: None,
                kind: "memory".into(),
                type_qname: String::new(),
            },
        ],
        edges: vec![
            EncodeGraphEdge {
                source: [0xB2; 16],
                target: [0xA1; 16],
                predicate: "acme:banked_at".into(),
                kind: "relation".into(),
                confidence: 0.75,
                event_at_unix_nanos: Some(1_700_000_000_000_000_000),
                polarity: Some(Polarity::Denied),
                modality: Some(Modality::Planned),
            },
            EncodeGraphEdge {
                source: [0xA1; 16],
                target: [0xB2; 16],
                predicate: "similar_to".into(),
                kind: "similar_to".into(),
                confidence: 0.5,
                event_at_unix_nanos: None,
                polarity: None,
                modality: None,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::memory::MEMORIES_BY_SCOPE_TABLE;

    #[test]
    fn repeated_citations_preserve_the_row_and_commit_its_membership() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = MemoryId::pack(1, 7, 3);
        let wtxn = db.write_txn().unwrap();
        assert_eq!(write_memory(&wtxn, scope, id).unwrap(), id);
        {
            let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
            row.access_count = 9;
            memories.insert(&id.to_be_bytes(), row).unwrap();
        }
        assert_eq!(write_memory(&wtxn, scope, id).unwrap(), id);
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.memory_id_bytes, id.to_be_bytes());
        assert_eq!(row.namespace_id, scope.namespace_id);
        assert_eq!(row.space_id_bytes, scope.space_id_bytes);
        assert_eq!(row.slot_id, 7);
        assert_eq!(row.slot_version, 3);
        assert_eq!(row.access_count, 9);
        let membership = rtxn.open_table(MEMORIES_BY_SCOPE_TABLE).unwrap();
        assert_eq!(
            membership
                .get(&(scope.namespace_id, scope.space_id_bytes, id.to_be_bytes()))
                .unwrap()
                .map(|entry| entry.value()),
            Some(())
        );
        assert_eq!(membership.iter().unwrap().count(), 1);
    }

    #[test]
    fn another_scope_cannot_rehome_a_cited_memory() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let scope = RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16]);
        let id = MemoryId::pack(1, 7, 0);
        let wtxn = db.write_txn().unwrap();
        write_memory(&wtxn, scope, id).unwrap();
        for requested in [
            RowScope::from_bytes(1, scope.space_id_bytes),
            RowScope::from_bytes(scope.namespace_id, [0xCD; 16]),
        ] {
            match write_memory(&wtxn, requested, id).unwrap_err() {
                ResidentMemoryError::ScopeMismatch {
                    id: refused,
                    resident,
                    requested: refused_scope,
                } => {
                    assert_eq!(refused, id);
                    assert_eq!(resident, scope);
                    assert_eq!(refused_scope, requested);
                }
                other => panic!("expected scope refusal, got {other:?}"),
            }
            let membership = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE).unwrap();
            assert!(membership
                .get(&(
                    requested.namespace_id,
                    requested.space_id_bytes,
                    id.to_be_bytes(),
                ))
                .unwrap()
                .is_none());
        }
        let memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let row = memories.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(row.namespace_id, scope.namespace_id);
        assert_eq!(row.space_id_bytes, scope.space_id_bytes);
    }
}
