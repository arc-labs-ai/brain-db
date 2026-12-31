//! A crash after a subject's key in a generation was destroyed and before the
//! checkpoint passed the records sealed under it: each record kind replays
//! at boot to the state the live lane reaches with no crash, and the
//! subject's erasure record completes.

use brain_core::EntityId;
use brain_metadata::space_edit::{
    read_space_edit_receipt, EntityMergeTerms, EntitySpelling, EntitySpellings, SpaceEdit,
    SpaceEditOp, SpaceEditOrigin,
};
use brain_metadata::tables::entity_mention::ENTITY_MENTIONS_TABLE;
use brain_metadata::tables::statement::OpenStatementRows;
use brain_metadata::{
    entity_embed_queue, entity_vector_rows, link_queue, read_space_entity_vectors_receipt,
    read_space_link_receipt, DerivationSettlement, DerivedCounts, DerivedEntity, DerivedGraph,
    EmbedCandidate, LinkStageOutcome, QualifiedName, SimilarLink, SourceLinks, SpaceEntityVectors,
};
use brain_storage::wal::payload::ClaimWriter;
use brain_storage::wal::payload::SpaceConsolidationPayload;
use brain_storage::wal::payload::{SpaceDerivationEntry, MAX_SPACE_SUBJECT_ERASE_LIMIT};

use super::super::super::space_operations::edit_record;
use super::*;

mod consolidation;

const TARGET: u8 = DIRTY_TARGET;
const TEXT: &str = "alpha beta gamma";
const ERASE: [u8; 16] = [0xE7; 16];
const ERASED_AT_UNIX_NANOS: u64 = 1_700_000_000_000_000_000;
const DERIVED_AT: u64 = 40;
const REQUEST: [u8; 16] = [0x44; 16];
const BATCH: [u8; 16] = [0x4C; 16];
const MODEL_FP: [u8; 16] = [0x3C; 16];
const VECTOR: [f32; brain_core::VECTOR_DIM] = [0.5; brain_core::VECTOR_DIM];

fn subject() -> SubjectId {
    SubjectId::from_bytes(POSTINGS_SUBJECT)
}

fn second_memory(fixture: &Fixture) -> MemoryId {
    MemoryId::pack(fixture.namespace.raw(), 41, 1)
}

/// The live lane's ENCODE of `memory` for the subject, sealed under the
/// subject's key.
fn subject_encode(
    fixture: &Fixture,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
    memory: MemoryId,
) -> SpaceEncodePayload {
    let generation = fixture
        .custody
        .open_generation_custody_existing(&fixture.paths)
        .unwrap();
    let (_, mut generation, ring) = generation.into_parts();
    let mut source = GenerationRootKeys::new(identity, &mut generation, ring.as_ref()).unwrap();
    let keys = PayloadKeys::admit(&mut source, binding, Some(subject())).unwrap();
    let space = identity.space();
    let request = RequestId::from(memory.to_be_bytes());
    let write = Write::single(
        WriteId::from_request(request, space),
        space,
        Phase::UpsertMemory {
            source_context: None,
            id: memory,
            text: SIBLING_TEXT.into(),
            vector: Some(Box::new([0.5; brain_core::VECTOR_DIM])),
            kind: MemoryKind::Episodic,
            salience: Salience::default(),
            session_id: SessionId(2),
            subject: Some(MemorySubject::new(subject()).unwrap()),
            tier: TrustTier::Observed,
            ingested_at: 12,
            arena_slot: memory.slot(),
            embedding_model_fp: MODEL,
            content_hash: None,
            deduplicate: false,
        },
    )
    .with_namespace(fixture.namespace)
    .with_request_hash([7; 32]);
    let intent = SpaceEncodeIntent::new(identity, &fixture.catalog, request, write).unwrap();
    brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, &keys).unwrap()
}

fn request_origin() -> DerivationOrigin {
    DerivationOrigin::Request {
        request_id: RequestId::from(REQUEST),
        request_digest: [0x45; 32],
    }
}

/// The record kinds a scenario seals, the subject's erasure last.
enum Sealed {
    Space(SpaceRecord),
    Edit(SpaceEditPayload),
    Consolidation(SpaceConsolidationPayload),
    Erase(SpaceSubjectErasePayload),
}

impl Sealed {
    fn wal_record(&self) -> WalRecord {
        match self {
            Self::Space(record) => record.wal_record(),
            Self::Edit(record) => record.wal_record(),
            Self::Consolidation(record) => record.wal_record(),
            Self::Erase(record) => record.wal_record(),
        }
    }

    fn replay(
        &self,
        recovery: &SpaceRecovery,
        stores: &NamespaceStores,
        lsn: Lsn,
    ) -> Result<(), MetadataSinkError> {
        match self {
            Self::Space(SpaceRecord::Encode(record)) => recovery.apply(stores, lsn, record),
            Self::Space(SpaceRecord::Derivation(record)) => {
                recovery.apply_derivation(stores, lsn, record)
            }
            Self::Space(SpaceRecord::Link(record)) => recovery.apply_link(stores, lsn, record),
            Self::Space(SpaceRecord::EntityVectors(record)) => {
                recovery.apply_entity_vectors(stores, lsn, record)
            }
            Self::Space(_) => panic!("no scenario seals this kind"),
            Self::Edit(record) => recovery.apply_edit(stores, lsn, record),
            Self::Consolidation(record) => recovery.apply_consolidation(stores, lsn, record),
            Self::Erase(record) => recovery.apply_subject_erase(stores, lsn, record),
        }
    }
}

/// Replays `records` from LSN `first` in one recovery and answers how many
/// entries it left out because their subject was erased.
fn replay_all(fixture: &Fixture, first: u64, records: &[Sealed]) -> u64 {
    let stores = stores_of(fixture);
    let recovery =
        SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
    for (offset, record) in records.iter().enumerate() {
        let lsn = Lsn(first + offset as u64);
        record
            .replay(&recovery, &stores, lsn)
            .unwrap_or_else(|error| panic!("replay at lsn {} refused: {error:?}", lsn.raw()));
    }
    let erased = recovery.erased_skipped.get();
    recovery.finish(&stores).unwrap();
    erased
}

/// The subject's keys in the generation destroyed and nothing swept: the
/// live erasure's first part, done before the crash.
fn destroy_subject_keys(
    fixture: &Fixture,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
) -> brain_crypto::Destroyed {
    let cache = CustodyCache::new(Some(fixture.custody.clone()));
    let signer = cache.sources().unwrap().signer().unwrap();
    cache
        .existing(fixture.namespace, &fixture.paths)
        .unwrap()
        .write(|keystore, ring| {
            GenerationRootKeys::new(identity, keystore, ring)?
                .destroy_subject_payload(
                    &signer,
                    binding,
                    subject(),
                    ERASED_AT_UNIX_NANOS / 1_000_000,
                )
                .map(|destroyed| *destroyed.data_key())
        })
        .unwrap()
}

/// Boot the shard over the fixture's WAL and shut it down. The fixture's
/// tombstones date from [`ERASED_AT_UNIX_NANOS`]; the boot's forget grace
/// outlasts them, so what the boot leaves is its replay's state and not a
/// later reclamation's.
fn boot(fixture: &Fixture) {
    let grace = brain_metadata::cascade::ForgetGrace::new(std::time::Duration::from_secs(
        100 * 365 * 24 * 3600,
    ))
    .unwrap();
    let config = fixture
        .spawn_config(Arc::new(ReadEmbedder))
        .with_forget_grace(grace);
    let (handle, joiner) = spawn_shard(0, config)
        .unwrap_or_else(|error| panic!("erased-subject replay refused the boot: {error}"));
    drop(handle);
    joiner.join().unwrap();
}

/// One scenario: a generation holding the subject's memory, the records the
/// live lane committed under the subject's key, and the subject's erasure.
struct Scenario {
    fixture: Fixture,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
    records: Vec<Sealed>,
}

impl Scenario {
    /// Publishes the generation, then has `seal` build and commit each record
    /// after the subject's ENCODE at LSN 1, as the live lane did; the
    /// subject's erasure follows them.
    fn new(
        seal: impl FnOnce(&Fixture, SpaceIdentity, GenerationBindingId, &mut Vec<Sealed>),
    ) -> Self {
        let fixture = Fixture::new();
        let (encode, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
        let mut records = vec![Sealed::Space(SpaceRecord::Encode(Box::new(encode)))];
        replay_all(&fixture, 1, &records);
        with_target(&fixture, |_, db, _, _| {
            let txn = db.write_txn().unwrap();
            brain_metadata::test_support::fixture_entity_types(&txn, fixture.namespace.raw());
            txn.commit().unwrap();
        });
        seal(&fixture, identity, binding, &mut records);
        records.push(Sealed::Erase(
            SpaceSubjectErasePayload::new(
                identity,
                fixture.namespace,
                subject(),
                RequestId::from(ERASE),
                ERASED_AT_UNIX_NANOS,
                MAX_SPACE_SUBJECT_ERASE_LIMIT,
            )
            .unwrap(),
        ));
        Self {
            fixture,
            identity,
            binding,
            records,
        }
    }

    fn erase_lsn(&self) -> u64 {
        self.records.len() as u64
    }

    /// The erasure run by the live lane after every record committed.
    fn live(self) -> Converged {
        let erase = self.records.last().unwrap();
        replay_all(&self.fixture, self.erase_lsn(), std::slice::from_ref(erase));
        Converged::read(&self.fixture, self.binding)
    }

    /// A crash after the erasure destroyed the subject's keys and before any
    /// sweep step, with the checkpoint behind every record; then a boot over
    /// the WAL. Answers the state, and the entries a second replay of the
    /// same WAL leaves out, which changes nothing.
    fn crashed(self) -> (Converged, u64) {
        destroy_subject_keys(&self.fixture, self.identity, self.binding);
        self.fixture
            .write_wal(self.records.iter().map(Sealed::wal_record).collect());

        boot(&self.fixture);

        let booted = Converged::read(&self.fixture, self.binding);
        let erased = replay_all(&self.fixture, 1, &self.records);
        assert_eq!(
            Converged::read(&self.fixture, self.binding),
            booted,
            "a second replay changes nothing"
        );
        (booted, erased)
    }
}

/// What the generation holds once the erasure completed, in terms every
/// fixture shares.
#[derive(Debug, PartialEq)]
struct Converged {
    key: SubjectKeyState,
    watermark: Option<u64>,
    memories: Vec<([u8; 16], bool, bool, Option<SubjectId>)>,
    statements: usize,
    extraction: Option<(u64, DerivedCounts, bool)>,
    request: Option<(u64, DerivedCounts, bool)>,
    edges: usize,
    link_queue: Vec<MemoryId>,
    link_receipt: Option<u64>,
    consolidation_queue: Vec<MemoryId>,
    consolidation_applied: Option<u64>,
    entity_queue: usize,
    entity_vectors: Vec<EntityId>,
    vectors_receipt: Option<u64>,
    mentions: usize,
    edit_receipts: Vec<Option<u64>>,
    entities: Vec<Option<(bool, Option<EntityId>)>>,
}

impl Converged {
    fn read(fixture: &Fixture, binding: GenerationBindingId) -> Self {
        let identity = with_target(fixture, |identity, _, _, _| identity);
        let key = {
            let generation = fixture
                .custody
                .open_generation_custody_existing(&fixture.paths)
                .unwrap();
            let (_, mut generation, ring) = generation.into_parts();
            GenerationRootKeys::new(identity, &mut generation, ring.as_ref())
                .unwrap()
                .entity_keys(binding)
                .unwrap()
                .subject_key_state(subject())
        };
        with_target(fixture, |identity, db, pin, keys| {
            let txn = db.read_txn().unwrap();
            let receipt = |origin| {
                read_space_derivation_receipt(&txn, identity, origin)
                    .unwrap()
                    .map(|receipt| (receipt.lsn().raw(), receipt.counts(), receipt.is_stale()))
            };
            let scope =
                RowScope::from_bytes(fixture.namespace.raw(), <[u8; 16]>::from(identity.space()));
            let frames = pin.generation().frame_paths().unwrap();
            Self {
                key,
                watermark: txn
                    .open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
                    .ok()
                    .and_then(|table| table.get(()).unwrap().map(|next| next.value() - 1)),
                memories: txn
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .iter()
                    .unwrap()
                    .map(|row| {
                        let (id, row) = row.unwrap();
                        let row = row.value();
                        (
                            id.value(),
                            row.is_active(),
                            row.is_hard_forgotten(),
                            row.subject(),
                        )
                    })
                    .collect(),
                statements: txn
                    .open_statement_rows()
                    .map(|table| redb::ReadableTableMetadata::len(&table).unwrap() as usize)
                    .unwrap_or_default(),
                extraction: receipt(DerivationOrigin::Extraction {
                    memory_id: fixture.memory(),
                }),
                request: receipt(request_origin()),
                edges: redb::ReadableTableMetadata::len(&txn.open_table(edge::EDGES_TABLE).unwrap())
                    .unwrap() as usize,
                link_queue: link_queue(&txn, 8).unwrap(),
                link_receipt: read_space_link_receipt(&txn, identity, BATCH)
                    .unwrap()
                    .map(|receipt| receipt.lsn().raw()),
                consolidation_queue: brain_metadata::consolidation_queue(&txn, 8)
                    .unwrap()
                    .into_iter()
                    .map(|(memory, _)| memory)
                    .collect(),
                consolidation_applied: brain_metadata::consolidation_applied_through(&txn)
                    .unwrap()
                    .map(Lsn::raw),
                entity_queue: entity_embed_queue(&txn, keys, 8).unwrap().len(),
                entity_vectors: entity_vector_rows(&txn, &frames, scope, keys, None, 8)
                    .unwrap()
                    .rows
                    .iter()
                    .map(|row| row.entity)
                    .collect(),
                vectors_receipt: read_space_entity_vectors_receipt(&txn, identity, BATCH)
                    .unwrap()
                    .map(|receipt| receipt.lsn().raw()),
                mentions: txn
                    .open_table(ENTITY_MENTIONS_TABLE)
                    .map(|table| redb::ReadableTableMetadata::len(&table).unwrap() as usize)
                    .unwrap_or_default(),
                edit_receipts: EDITS
                    .iter()
                    .map(|request| {
                        read_space_edit_receipt(
                            &txn,
                            identity,
                            fixture.namespace,
                            RequestId::from(*request),
                        )
                        .unwrap()
                        .map(|receipt| receipt.lsn().raw())
                    })
                    .collect(),
                entities: [ACME, BETA]
                    .iter()
                    .map(|id| {
                        brain_metadata::entity_identity_get(&txn, EntityId::from_bytes(*id))
                            .unwrap()
                            .map(|row| (row.is_tombstoned(), row.merged_into()))
                    })
                    .collect(),
            }
        })
    }
}

/// The live lane's one derivation record of `members`.
fn derivation_record(
    fixture: &Fixture,
    members: impl FnOnce(SpaceIdentity) -> Vec<SpaceDerivation>,
) -> SpaceRecord {
    let payload = with_target(fixture, |identity, _, _, keys| {
        let entries = members(identity)
            .iter()
            .map(|member| {
                let origin = match member.origin() {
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
                };
                SpaceDerivationEntry::new(
                    origin,
                    member.stamp(),
                    member.subject().map(SubjectId::to_bytes),
                    member.seal_wal_body(keys).unwrap(),
                )
                .unwrap()
            })
            .collect();
        SpaceDerivationPayload::new(identity, fixture.namespace, entries).unwrap()
    });
    SpaceRecord::Derivation(payload)
}

fn commit_next(fixture: &Fixture, records: &mut Vec<Sealed>, record: SpaceRecord) {
    let record = Sealed::Space(record);
    replay_all(
        fixture,
        records.len() as u64 + 1,
        std::slice::from_ref(&record),
    );
    records.push(record);
}

/// The subject's memory's extraction, sealed under the subject's key, and a
/// tenant request, sealed under the space payload key, in one record.
fn mixed_derivation(fixture: &Fixture) -> SpaceRecord {
    let extraction = with_target(fixture, |identity, db, _, _| {
        failed_extraction(
            db,
            identity,
            fixture.namespace,
            fixture.memory(),
            Some(subject()),
            1,
            DERIVED_AT,
        )
    });
    derivation_record(fixture, |identity| {
        let tenant = {
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(Vec::new(), Vec::new(), Vec::new()).unwrap(),
            );
            SpaceDerivation::new(
                identity,
                fixture.namespace,
                request_origin(),
                None,
                SessionId(2),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    DERIVED_AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap();
        vec![extraction, tenant]
    })
}

#[test]
fn hard_forget_checkpoints_each_touched_ivf_list_once_across_crash_and_replay() {
    use brain_metadata::tables::memory_ivf_list::{
        commit_placements, erasure_epoch, pending_erasure_lists, placement, PlacementCommit,
    };
    use brain_metadata::tables::vector_pointer::memory_vector_pointer_get;
    use brain_metadata::{GenerationSubjectErased, SubjectSweep, SubjectSweepLimit};

    // Three placed memories touch two lists; the fourth is still pending.
    let lists = [Some(2), Some(2), Some(7), None];
    let steps = lists.len() + 1;
    for committed_steps in std::iter::once(None).chain((0..=steps).map(Some)) {
        let fixture = Fixture::new();
        let recovery =
            || SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
        let (first, binding, identity) = fixture.subject_payload(TARGET, TEXT, true);
        let ids = [
            fixture.memory(),
            second_memory(&fixture),
            MemoryId::pack(fixture.namespace.raw(), 42, 1),
            MemoryId::pack(fixture.namespace.raw(), 43, 1),
        ];
        let encodes: Vec<_> = std::iter::once(first)
            .chain(
                ids[1..]
                    .iter()
                    .map(|&id| subject_encode(&fixture, identity, binding, id)),
            )
            .collect();
        let lsn = Lsn(encodes.len() as u64 + 1);
        let erase = SpaceSubjectErasePayload::new(
            identity,
            fixture.namespace,
            subject(),
            RequestId::from(ERASE),
            ERASED_AT_UNIX_NANOS,
            1,
        )
        .unwrap();
        {
            let stores = stores_of(&fixture);
            let replay = recovery();
            for (index, encode) in encodes.iter().enumerate() {
                replay
                    .apply(&stores, Lsn(index as u64 + 1), encode)
                    .unwrap();
            }
            replay.finish(&stores).unwrap();
        }
        with_target(&fixture, |_, db, _, _| {
            let txn = db.write_txn().unwrap();
            let mut membership = PlacementCommit::new(1);
            for (id, list) in ids.into_iter().zip(lists) {
                if let Some(list) = list {
                    membership.place(id, list);
                }
            }
            assert_eq!(commit_placements(&txn, &membership).unwrap().placed(), 3);
            txn.commit().unwrap();
        });
        fixture.write_wal(
            encodes
                .iter()
                .map(SpaceEncodePayload::wal_record)
                .chain(std::iter::once(erase.wal_record()))
                .collect(),
        );

        if let Some(committed_steps) = committed_steps {
            let destruction = destroy_subject_keys(&fixture, identity, binding);
            let licence = GenerationSubjectErased::new(identity, subject(), &destruction).unwrap();
            let stores = stores_of(&fixture);
            let replay = recovery();
            let owner = replay
                .ensure_owner(&stores, identity, fixture.namespace, lsn)
                .unwrap()
                .unwrap();
            // At the first boundary, also abandon a prepared sweep transaction.
            for step in 1..=committed_steps.max(1) {
                let swept = owner
                    .custody()
                    .write(|keystore, ring| {
                        let root = GenerationRootKeys::new(identity, keystore, ring)?;
                        let result = owner.commit_step(|records, txn| {
                            let swept = licence
                                .sweep_record_step(
                                    records,
                                    &txn,
                                    &root,
                                    binding,
                                    fixture.namespace,
                                    SubjectSweepLimit::new(1).unwrap(),
                                    lsn,
                                )
                                .map_err(SubjectEraseError::Rows)?;
                            if committed_steps > 0 {
                                txn.commit()
                                    .map_err(|error| SubjectEraseError::Store(error.into()))?;
                            }
                            Ok(swept)
                        });
                        Ok(result)
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(matches!(swept, SubjectSweep::Done(_)), step == steps);
            }
        }
        with_target(&fixture, |_, db, _, _| {
            let txn = db.read_txn().unwrap();
            let committed = committed_steps.unwrap_or_default();
            assert_eq!(erasure_epoch(&txn).unwrap(), u64::from(committed > 0));
            let expected: std::collections::BTreeSet<_> = lists
                .into_iter()
                .take(committed)
                .flatten()
                .map(|list| (list, 1))
                .collect();
            assert_eq!(
                pending_erasure_lists(&txn, None, lists.len()).unwrap(),
                expected.into_iter().collect::<Vec<_>>(),
                "list checkpoint at crash after {committed_steps:?} sweep steps"
            );
            for (index, id) in ids.into_iter().enumerate() {
                assert_eq!(
                    placement(&txn, id).unwrap().map(|row| row.list()),
                    lists[index].filter(|_| index >= committed)
                );
            }
        });
        let assert_erased = || {
            with_target(&fixture, |_, db, _, keys| {
                let txn = db.read_txn().unwrap();
                assert_eq!(keys.subject_key_state(subject()), SubjectKeyState::Erased);
                assert_eq!(erasure_epoch(&txn).unwrap(), 1);
                assert_eq!(
                    pending_erasure_lists(&txn, None, lists.len()).unwrap(),
                    [(2, 1), (7, 1)]
                );
                assert_eq!(pending_erasure_lists(&txn, Some(2), 1).unwrap(), [(7, 1)]);
                let next = txn.open_table(NEXT_LSN_TABLE).unwrap();
                assert_eq!(next.get(()).unwrap().unwrap().value(), lsn.raw() + 1);
                let memories = txn.open_table(MEMORIES_TABLE).unwrap();
                for id in ids {
                    let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
                    assert!(row.is_hard_forgotten());
                    assert_eq!(row.subject(), None);
                    assert!(memory_vector_pointer_get(&txn, id).unwrap().is_none());
                    assert!(placement(&txn, id).unwrap().is_none());
                }
            });
        };
        boot(&fixture);
        assert_erased();
        {
            let stores = stores_of(&fixture);
            let replay = recovery();
            replay.apply_subject_erase(&stores, lsn, &erase).unwrap();
            replay.finish(&stores).unwrap();
        }
        assert_erased();
    }
}

/// A derivation record naming the erased subject in one entry and the space
/// in another: the boot applies the tenant entry, leaves out the subject's,
/// and converges to the live erasure's state.
#[test]
fn derivation_of_an_erased_subject_converges_after_a_crash() {
    let seal =
        |fixture: &Fixture, _: SpaceIdentity, _: GenerationBindingId, records: &mut Vec<Sealed>| {
            commit_next(fixture, records, mixed_derivation(fixture));
        };
    let live = Scenario::new(seal).live();
    let (crashed, erased) = Scenario::new(seal).crashed();

    assert_eq!(crashed, live);
    assert_eq!(crashed.key, SubjectKeyState::Erased);
    assert_eq!(crashed.watermark, Some(3));
    assert_eq!(crashed.request.map(|(lsn, ..)| lsn), Some(2));
    assert_eq!(crashed.extraction.map(|(lsn, ..)| lsn), Some(2));
    assert_eq!(erased, 2, "the subject's ENCODE and its derivation entry");
}

/// A generation behind its WAL when the subject's key was destroyed: the
/// tenant entry applies at the record's LSN, the subject's entry is left out
/// and the erasure that follows sweeps the subject's memory.
#[test]
fn derivation_of_an_erased_subject_applies_only_other_entries() {
    let scenario = Scenario::new(|fixture, _, _, records| {
        records.push(Sealed::Space(mixed_derivation(fixture)));
    });
    destroy_subject_keys(&scenario.fixture, scenario.identity, scenario.binding);

    let erased = replay_all(&scenario.fixture, 1, &scenario.records);

    let state = Converged::read(&scenario.fixture, scenario.binding);
    assert_eq!(erased, 2, "the subject's ENCODE and its derivation entry");
    assert_eq!(state.request.map(|(lsn, ..)| lsn), Some(2));
    assert_eq!(state.extraction, None, "the subject's entry is left out");
    assert_eq!(state.statements, 0);
    assert_eq!(state.watermark, Some(3));
    assert!(state
        .memories
        .iter()
        .all(|(_, active, _, subject)| !active && subject.is_none()));
}

/// An entry naming a subject whose key was never admitted, so never erased,
/// still refuses its record.
#[test]
fn derivation_entry_of_a_never_admitted_subject_still_refuses() {
    let fixture = Fixture::new();
    let (encode, _, _) = fixture.subject_payload(TARGET, TEXT, true);
    replay_all(
        &fixture,
        1,
        &[Sealed::Space(SpaceRecord::Encode(Box::new(encode)))],
    );
    let stranger = SubjectId::from_bytes([0x77; 16]);
    let payload = with_target(&fixture, |identity, _, _, keys| {
        let sealed = {
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(Vec::new(), Vec::new(), Vec::new()).unwrap(),
            );
            SpaceDerivation::new(
                identity,
                fixture.namespace,
                request_origin(),
                Some(subject()),
                SessionId(2),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    DERIVED_AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()
        .seal_wal_body(keys)
        .unwrap();
        let entry = SpaceDerivationEntry::new(
            SpaceDerivationOrigin::Request {
                request_id: RequestId::from(REQUEST),
                request_hash: [0x45; 32],
            },
            brain_core::derivation_order::DerivationStamp::new(
                brain_core::derivation_order::OriginKey::new(1).unwrap(),
                DERIVED_AT,
            )
            .unwrap(),
            Some(stranger.to_bytes()),
            sealed,
        )
        .unwrap();
        SpaceDerivationPayload::new(identity, fixture.namespace, vec![entry]).unwrap()
    });
    let stores = stores_of(&fixture);
    let recovery =
        SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();

    let refused = recovery
        .apply_derivation(&stores, Lsn(2), &payload)
        .unwrap_err();

    assert!(
        matches!(&refused, MetadataSinkError::ScopeMismatch(detail)
            if detail.starts_with("space derivation at lsn 2 refused")),
        "{refused:?}"
    );
    assert_eq!(recovery.erased_skipped.get(), 0);
}

/// An entity the erased subject named, and its vector sealed under the
/// subject's key: the boot settles the vector record without opening it and
/// the erasure drops the orphaned entity's vector, as live.
#[test]
fn entity_vectors_of_an_erased_subject_converge_after_a_crash() {
    let seal =
        |fixture: &Fixture, _: SpaceIdentity, _: GenerationBindingId, records: &mut Vec<Sealed>| {
            let created = derivation_record(fixture, |identity| {
                let entity = DerivedEntity::new(
                    EntityId::from_bytes([0x45; 16]),
                    QualifiedName::parse("fixture:Concept").unwrap(),
                    "Acme Corporation".into(),
                    Vec::new(),
                    0.9,
                )
                .unwrap();
                vec![{
                    let settlement = DerivationSettlement::Graph(
                        DerivedGraph::new(vec![entity], Vec::new(), Vec::new()).unwrap(),
                    );
                    SpaceDerivation::new(
                        identity,
                        fixture.namespace,
                        request_origin(),
                        Some(subject()),
                        SessionId(2),
                        brain_core::derivation_order::DerivationStamp::new(
                            brain_core::derivation_order::OriginKey::new(
                                settlement.source_revision().unwrap_or(1),
                            )
                            .unwrap(),
                            DERIVED_AT,
                        )
                        .unwrap(),
                        settlement,
                    )
                }
                .unwrap()]
            });
            commit_next(fixture, records, created);
            let payload = with_target(fixture, |identity, db, _, keys| {
                let txn = db.read_txn().unwrap();
                let [EmbedCandidate::Embed(request)] =
                    &entity_embed_queue(&txn, keys, 8).unwrap()[..]
                else {
                    panic!("the subject's entity is queued with its spelling");
                };
                assert_eq!(request.sealed_under(), Some(subject()));
                let entry = request.clone().into_entry(MODEL_FP, &VECTOR).unwrap();
                let sealed = SpaceEntityVectors::new(
                    identity,
                    fixture.namespace,
                    BATCH,
                    DERIVED_AT,
                    vec![entry],
                )
                .unwrap()
                .seal(keys)
                .unwrap();
                SpaceEntityVectorsPayload::new(
                    identity,
                    fixture.namespace,
                    BATCH,
                    DERIVED_AT,
                    sealed.body().to_vec(),
                )
                .unwrap()
            });
            commit_next(fixture, records, SpaceRecord::EntityVectors(payload));
        };
    let live = Scenario::new(seal).live();
    let (crashed, erased) = Scenario::new(seal).crashed();

    assert_eq!(crashed, live);
    assert_eq!(crashed.watermark, Some(4));
    assert_eq!(crashed.vectors_receipt, Some(3));
    assert!(crashed.entity_vectors.is_empty(), "{crashed:?}");
    assert_eq!(
        erased, 3,
        "the subject's ENCODE, its derivation entry and its vector entry"
    );
}

/// A link batch between two of the erased subject's memories: links seal
/// nothing, so the batch replays as written and the erasure unlinks it, as
/// live.
#[test]
fn links_of_an_erased_subject_converge_after_a_crash() {
    let seal = |fixture: &Fixture,
                identity: SpaceIdentity,
                binding: GenerationBindingId,
                records: &mut Vec<Sealed>| {
        let second = subject_encode(fixture, identity, binding, second_memory(fixture));
        commit_next(fixture, records, SpaceRecord::Encode(Box::new(second)));
        let linked = SourceLinks::new(
            fixture.memory(),
            LinkStageOutcome::Linked,
            vec![SimilarLink::new(second_memory(fixture), 0.9).unwrap()],
            LinkStageOutcome::Empty,
        )
        .unwrap();
        let unlinked = SourceLinks::empty(second_memory(fixture)).unwrap();
        let body = SpaceLinkBatch::new(
            identity,
            fixture.namespace,
            BATCH,
            DERIVED_AT,
            vec![linked, unlinked],
        )
        .unwrap()
        .encode_body();
        let payload =
            SpaceLinkPayload::new(identity, fixture.namespace, BATCH, DERIVED_AT, body).unwrap();
        commit_next(fixture, records, SpaceRecord::Link(payload));
        let edges = with_target(fixture, |_, db, _, _| {
            let txn = db.read_txn().unwrap();
            redb::ReadableTableMetadata::len(&txn.open_table(edge::EDGES_TABLE).unwrap()).unwrap()
        });
        assert_eq!(edges, 2, "the live lane linked the subject's memory");
    };
    let live = Scenario::new(seal).live();
    let (crashed, erased) = Scenario::new(seal).crashed();

    assert_eq!(crashed, live);
    assert_eq!(crashed.watermark, Some(4));
    assert_eq!(crashed.link_receipt, Some(3));
    assert_eq!(
        crashed.edges, 0,
        "the erasure unlinked the subject's memory"
    );
    assert_eq!(erased, 2, "the subject's two ENCODEs");
}

/// The request ids of the subject's entity edits.
const EDITS: [[u8; 16]; 2] = [[0x46; 16], [0x47; 16]];
const ACME: [u8; 16] = [0x45; 16];

/// The subject's entity, created by a request sealed under the subject's
/// key.
fn subject_entity(fixture: &Fixture) -> SpaceRecord {
    derivation_record(fixture, |identity| {
        let entity = DerivedEntity::new(
            EntityId::from_bytes(ACME),
            QualifiedName::parse("fixture:Concept").unwrap(),
            "Acme Corporation".into(),
            Vec::new(),
            0.9,
        )
        .unwrap();
        vec![{
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(vec![entity], Vec::new(), Vec::new()).unwrap(),
            );
            SpaceDerivation::new(
                identity,
                fixture.namespace,
                request_origin(),
                Some(subject()),
                SessionId(2),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    DERIVED_AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()]
    })
}

/// The live lane's record of the subject's `op` under `request`, its
/// spellings sealed under the subject's key.
fn subject_edit(fixture: &Fixture, request: [u8; 16], op: SpaceEditOp) -> SpaceEditPayload {
    with_target(fixture, |identity, _, _, keys| {
        let origin = SpaceEditOrigin {
            identity,
            namespace: fixture.namespace,
            request_id: RequestId::from(request),
            request_digest: [0x48; 32],
            at_unix_nanos: DERIVED_AT + 1,
            writer: ClaimWriter::new(2, 7, 8, None, None).unwrap(),
            subject: Some(subject()),
        };
        edit_record(&SpaceEdit::new(origin, op).unwrap(), keys).unwrap()
    })
}

/// The subject's entity, then an alias added and a rename by the subject,
/// each committed live before the erasure.
fn entity_edits(fixture: &Fixture, records: &mut Vec<Sealed>, commit: bool) {
    let mut push = |record: Sealed| {
        if commit {
            replay_all(
                fixture,
                records.len() as u64 + 1,
                std::slice::from_ref(&record),
            );
        }
        records.push(record);
    };
    push(Sealed::Space(subject_entity(fixture)));
    let update = SpaceEditOp::EntityUpdate {
        id: EntityId::from_bytes(ACME),
        session: SessionId::NONE,
        spellings: EntitySpellings::new(vec![EntitySpelling::new("Acme").unwrap()], None).unwrap(),
    };
    push(Sealed::Edit(subject_edit(fixture, EDITS[0], update)));
    let rename = SpaceEditOp::EntityRename {
        id: EntityId::from_bytes(ACME),
        session: SessionId::NONE,
        spelling: EntitySpelling::new("Acme Inc").unwrap(),
    };
    push(Sealed::Edit(subject_edit(fixture, EDITS[1], rename)));
}

/// The erased subject's alias and rename of its entity: the boot leaves
/// both edits out, as their spellings open under no key, and converges to
/// the live erasure's state.
#[test]
fn entity_edits_of_an_erased_subject_converge_after_a_crash() {
    let seal =
        |fixture: &Fixture, _: SpaceIdentity, _: GenerationBindingId, records: &mut Vec<Sealed>| {
            entity_edits(fixture, records, true);
        };
    let live = Scenario::new(seal).live();
    let (crashed, erased) = Scenario::new(seal).crashed();

    assert_eq!(crashed, live);
    assert_eq!(crashed.key, SubjectKeyState::Erased);
    assert_eq!(crashed.watermark, Some(5));
    assert_eq!(
        crashed.edit_receipts,
        vec![Some(3), Some(4)],
        "the live lane's receipts stand"
    );
    assert_eq!(
        crashed.mentions, 0,
        "the erasure swept the subject's spellings"
    );
    assert_eq!(
        erased, 4,
        "the subject's ENCODE, its derivation entry and its two edits"
    );
}

/// A generation behind its WAL when the subject's key was destroyed: the
/// subject's edits are left out unapplied, and the erasure completes.
#[test]
fn entity_edits_of_an_erased_subject_are_left_out_unapplied() {
    let scenario = Scenario::new(|fixture, _, _, records| entity_edits(fixture, records, false));
    destroy_subject_keys(&scenario.fixture, scenario.identity, scenario.binding);

    let erased = replay_all(&scenario.fixture, 1, &scenario.records);

    let state = Converged::read(&scenario.fixture, scenario.binding);
    assert_eq!(erased, 4);
    assert_eq!(state.edit_receipts, vec![None, None]);
    assert_eq!(state.mentions, 0);
    assert_eq!(state.watermark, Some(5));
}

/// An edit sealed for a subject whose key was never admitted, so never
/// erased, still refuses its record.
#[test]
fn entity_edit_of_a_never_admitted_subject_still_refuses() {
    let fixture = Fixture::new();
    let (encode, _, _) = fixture.subject_payload(TARGET, TEXT, true);
    replay_all(
        &fixture,
        1,
        &[Sealed::Space(SpaceRecord::Encode(Box::new(encode)))],
    );
    let stranger = SubjectId::from_bytes([0x77; 16]);
    let record = subject_edit(
        &fixture,
        EDITS[0],
        SpaceEditOp::EntityRename {
            id: EntityId::from_bytes(ACME),
            session: SessionId::NONE,
            spelling: EntitySpelling::new("Acme").unwrap(),
        },
    );
    // The clear subject is the stranger's; the sealed part is the subject's.
    let mut body = record.body().to_vec();
    let subject_at = 1 + 32 + 1 + 8 + 8 + 1 + 1 + 1;
    body[subject_at..subject_at + 16].copy_from_slice(&stranger.to_bytes());
    let record = SpaceEditPayload::new(
        record.identity(),
        record.local_namespace(),
        record.request_id(),
        record.at_unix_nanos(),
        body,
    )
    .unwrap();
    let stores = stores_of(&fixture);
    let recovery =
        SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();

    let refused = recovery.apply_edit(&stores, Lsn(2), &record).unwrap_err();

    assert!(
        matches!(&refused, MetadataSinkError::Corruption(detail)
            if detail.starts_with("space edit at lsn 2 refused")),
        "{refused:?}"
    );
    assert_eq!(recovery.erased_skipped.get(), 0);
}

const BETA: [u8; 16] = [0x49; 16];

/// The subject's two entities, both created by one request sealed under the
/// subject's key.
fn subject_entities(fixture: &Fixture) -> SpaceRecord {
    derivation_record(fixture, |identity| {
        let entity = |id, name: &str| {
            DerivedEntity::new(
                EntityId::from_bytes(id),
                QualifiedName::parse("fixture:Concept").unwrap(),
                name.into(),
                Vec::new(),
                0.9,
            )
            .unwrap()
        };
        vec![{
            let settlement = DerivationSettlement::Graph(
                DerivedGraph::new(
                    vec![entity(ACME, "Acme Corporation"), entity(BETA, "Beta Labs")],
                    Vec::new(),
                    Vec::new(),
                )
                .unwrap(),
            );
            SpaceDerivation::new(
                identity,
                fixture.namespace,
                request_origin(),
                Some(subject()),
                SessionId(2),
                brain_core::derivation_order::DerivationStamp::new(
                    brain_core::derivation_order::OriginKey::new(
                        settlement.source_revision().unwrap_or(1),
                    )
                    .unwrap(),
                    DERIVED_AT,
                )
                .unwrap(),
                settlement,
            )
        }
        .unwrap()]
    })
}

/// The subject's two entities, then a merge of one into the other and a
/// tombstone of the survivor: edits whose records seal nothing.
fn unsealed_entity_edits(fixture: &Fixture, records: &mut Vec<Sealed>, commit: bool) {
    let mut push = |record: Sealed| {
        if commit {
            replay_all(
                fixture,
                records.len() as u64 + 1,
                std::slice::from_ref(&record),
            );
        }
        records.push(record);
    };
    push(Sealed::Space(subject_entities(fixture)));
    let merge = SpaceEditOp::EntityMerge {
        survivor: EntityId::from_bytes(ACME),
        merged: EntityId::from_bytes(BETA),
        terms: EntityMergeTerms::new(0.9, "same company", 60).unwrap(),
    };
    push(Sealed::Edit(subject_edit(fixture, EDITS[0], merge)));
    let tombstone = SpaceEditOp::EntityTombstone {
        id: EntityId::from_bytes(ACME),
    };
    push(Sealed::Edit(subject_edit(fixture, EDITS[1], tombstone)));
}

/// The erased subject's entities merged and tombstoned before the erasure:
/// the boot converges to the live erasure's state, the merge and tombstone
/// standing.
#[test]
fn unsealed_entity_edits_of_an_erased_subject_converge_after_a_crash() {
    let seal =
        |fixture: &Fixture, _: SpaceIdentity, _: GenerationBindingId, records: &mut Vec<Sealed>| {
            unsealed_entity_edits(fixture, records, true);
        };
    let live = Scenario::new(seal).live();
    let (crashed, erased) = Scenario::new(seal).crashed();

    assert_eq!(crashed, live);
    assert_eq!(
        crashed.entities,
        vec![
            Some((true, None)),
            Some((false, Some(EntityId::from_bytes(ACME))))
        ],
        "the survivor tombstoned, the merged entity redirected to it"
    );
    assert_eq!(crashed.edit_receipts, vec![Some(3), Some(4)]);
    assert_eq!(erased, 2, "the subject's ENCODE and its derivation entry");
}

/// A generation behind its WAL when the subject's key was destroyed: the
/// boot leaves out the subject's entities, so the merge and tombstone naming
/// them are left out unapplied too, and the erasure completes.
#[test]
fn unsealed_entity_edits_of_an_erased_subject_are_left_out_unapplied() {
    let (state, erased) =
        Scenario::new(|fixture, _, _, records| unsealed_entity_edits(fixture, records, false))
            .crashed();

    assert_eq!(
        erased, 4,
        "the subject's ENCODE, its derivation entry, the merge and the tombstone"
    );
    assert_eq!(state.edit_receipts, vec![None, None]);
    assert_eq!(state.entities, vec![None, None]);
    assert_eq!(state.mentions, 0);
    assert_eq!(state.watermark, Some(5));
}

/// An edit naming an entity its generation never held, where replay left
/// out no erased subject's entries, still refuses its record.
#[test]
fn unsealed_entity_edit_of_an_absent_entity_still_refuses() {
    let fixture = Fixture::new();
    let (encode, _, _) = fixture.subject_payload(TARGET, TEXT, true);
    let tombstone = SpaceEditOp::EntityTombstone {
        id: EntityId::from_bytes(ACME),
    };
    let records = [
        Sealed::Space(SpaceRecord::Encode(Box::new(encode))),
        Sealed::Edit(subject_edit(&fixture, EDITS[0], tombstone)),
    ];
    let stores = stores_of(&fixture);
    let recovery =
        SpaceRecovery::new(fixture.custody.clone(), Vec::new(), REPAIR_CAPACITY).unwrap();
    records[0].replay(&recovery, &stores, Lsn(1)).unwrap();

    let refused = records[1].replay(&recovery, &stores, Lsn(2)).unwrap_err();

    assert!(
        matches!(&refused, MetadataSinkError::Corruption(detail)
            if detail.starts_with("space edit at lsn 2 refused") && detail.contains("not found")),
        "{refused:?}"
    );
    assert_eq!(recovery.erased_skipped.get(), 0);
}
