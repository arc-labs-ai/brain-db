use std::num::{NonZeroU64, NonZeroUsize};
use std::time::Duration;

use brain_core::{MemoryId, RequestId, SessionId, TrustTier};
use brain_metadata::space_stats::{record_transition, StatsBudget, StatsImage};
use brain_metadata::tables::memory::{MemoryMetadata, MemoryVersion, MEMORIES_TABLE};
use brain_metadata::{
    MetadataDb, RowScope, SpacePlacement, SpacePlacements, SubjectDataKeys, VersionRead,
};
use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
use brain_storage::wal::Lsn;
use brain_storage::NamespacePaths;
use tempfile::TempDir;

use super::super::planning_count_reads_on_this_thread;
use super::*;
use crate::executor::resident_space_vectors::fixture::{axis, id, Generation, Memory, NAMESPACE};
use crate::executor::ResidentSpaceRecords;
use crate::query::{
    AdmittedRows, AnnState, VectorAccess, VectorAccessStats, VectorCosts, VectorRegime,
};

pub fn resident_with_facets(
    memories: &[(Memory, MemoryKind)],
    text: &str,
) -> (ResidentSpaceRecords, TempDir, SpacePlacement) {
    let rows: Vec<_> = memories.iter().map(|(memory, _)| *memory).collect();
    let (records, dir) = Generation::resident(&rows, text);
    let identity = records.identity();
    let namespace = NamespacePaths::at(dir.path(), identity.namespace());
    let control = MetadataDb::open(namespace.metadata_db()).unwrap();
    let placement = SpacePlacements::new(control.db(), identity.namespace(), NonZeroU64::MIN)
        .unwrap()
        .lookup(identity.space())
        .unwrap()
        .unwrap();
    if memories.is_empty() {
        return (records, dir, placement);
    }
    let scope = RowScope::new(NAMESPACE, identity.space());
    let writer = records.try_write(identity).unwrap();
    writer
        .resident()
        .commit_with_records(placement, std::convert::identity, |db, txn| {
            let (lsn, at) = next_fixture_publication(db, scope);
            txn.with_graph_versions(scope, std::convert::identity, |txn| {
                let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
                for (memory, kind) in memories {
                    let key = id(memory.slot);
                    let row = MemoryMetadata::new_active(
                        key,
                        NAMESPACE,
                        identity.space(),
                        SessionId(memory.session),
                        memory.slot,
                        key.version(),
                        None,
                        TrustTier::Observed,
                        *kind,
                        memory.model,
                        0.5,
                        u32::try_from(text.len()).unwrap(),
                        memory.at,
                    );
                    MemoryVersion::write_head(txn, &mut table, &row)?;
                    record_transition(
                        txn,
                        &StatsBudget::PER_SPACE,
                        None,
                        Some(StatsImage::of(&row)),
                    )
                    .unwrap();
                }
                Ok(())
            })
            .unwrap();
            txn.stage_record_publication(scope, lsn, 0, at).unwrap();
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
    drop(writer);
    (records, dir, placement)
}

fn next_fixture_publication(db: &MetadataDb, scope: RowScope) -> (Lsn, u64) {
    let read = db.read_txn().unwrap();
    let previous = VersionRead::open(&read, scope, None)
        .unwrap()
        .record()
        .expect("fixture memory versions have already been published");
    (Lsn(previous.wal_order().0 + 1), previous.recorded_at())
}

pub fn soft_forget(
    records: &ResidentSpaceRecords,
    placement: SpacePlacement,
    memory_id: MemoryId,
    at: u64,
) -> Lsn {
    let identity = records.identity();
    let scope = RowScope::new(NAMESPACE, identity.space());
    let writer = records.try_write(identity).unwrap();
    writer
        .resident()
        .commit_with_records(placement, std::convert::identity, |db, txn| {
            let (lsn, _) = next_fixture_publication(db, scope);
            txn.with_graph_versions(
                scope,
                |error| panic!("fixture graph version edit: {error}"),
                |txn| {
                    db.forget_memory_in_txn(
                        txn,
                        lsn.raw(),
                        at,
                        &ForgetPayload {
                            memory_id,
                            request_id: RequestId::from([1; 16]),
                            space_id: identity.space(),
                            namespace_id: NAMESPACE,
                            mode: ForgetMode::Soft,
                            reason: ForgetReason::ClientRequest,
                        },
                    )
                },
            )
            .unwrap();
            txn.stage_record_publication(scope, lsn, 0, at).unwrap();
            txn.commit().unwrap();
            Ok(lsn)
        })
        .unwrap()
}

#[test]
fn a_counted_predicate_reports_its_matches_without_reading_rows() {
    use MemoryKind::{Consolidated, Episodic, Semantic};

    let vector = axis(1);
    let memories = [
        (Memory::new(1, vector), Episodic),
        (Memory::new(2, vector), Episodic),
        (Memory::new(3, vector), Semantic),
        (Memory::new(4, vector), Semantic),
        (Memory::new(5, vector), Consolidated),
    ];
    let (records, _dir, placement) = resident_with_facets(&memories, "cue");
    let read = records.try_read(records.identity()).unwrap();
    let episodic = MatchFacet::Kinds([Episodic].into_iter().collect());
    assert_eq!(
        read.planning_counts().predicate_matches(episodic),
        PredicateMatches::exactly(2)
    );
    drop(read);

    soft_forget(&records, placement, id(1), memories[0].0.at + 1);

    let read = records.try_read(records.identity()).unwrap();
    let store_reads = planning_count_reads_on_this_thread();
    let counts = read.planning_counts();
    for (facet, expected) in [
        (episodic, 1),
        (
            MatchFacet::Kinds([Episodic, Semantic, Episodic].into_iter().collect()),
            3,
        ),
        (MatchFacet::Kinds([Consolidated].into_iter().collect()), 1),
        (MatchFacet::Forgotten, 1),
    ] {
        assert_eq!(
            counts.predicate_matches(facet),
            if facet == MatchFacet::Forgotten {
                PredicateMatches::at_most(expected)
            } else {
                PredicateMatches::exactly(expected)
            }
        );
    }
    assert_eq!(planning_count_reads_on_this_thread(), store_reads);
}

#[test]
fn a_predicate_without_an_in_memory_count_builds_no_match_set_and_scans() {
    // Equal row costs make one counted candidate cheaper than scanning both rows.
    let counted = PlanningCounts::new(
        2,
        0,
        0,
        LexicalState::Absent,
        0,
        0,
        PostingsTotals::default(),
    )
    .with_facet_counts([Some(1), None, Some(0)], Some(1));
    let known = MatchFacet::Kinds([MemoryKind::Episodic].into_iter().collect());
    let partly_unknown = MatchFacet::Kinds(
        [MemoryKind::Episodic, MemoryKind::Semantic]
            .into_iter()
            .collect(),
    );
    let unit = Duration::from_micros(1);
    let stats = VectorAccessStats::new(
        AnnState::Absent,
        VectorCosts::new(Some(unit), None, None),
        Duration::from_secs(1),
        NonZeroUsize::MIN,
    );
    let regime = |matches: PredicateMatches| {
        let stats = if matches.upper().is_some() {
            stats.with_admitted(AdmittedRows::Filtered {
                matches,
                tombstones: false,
            })
        } else {
            stats.for_filtered_read()
        };
        VectorAccess::plan(2, &stats, NonZeroUsize::MIN).regime()
    };
    let store_reads = planning_count_reads_on_this_thread();
    assert_eq!(
        regime(counted.predicate_matches(known)),
        VectorRegime::OverMatches { matches: 1 }
    );
    for (counts, facet) in [
        (counted, partly_unknown),
        (counted.into_stale(), known),
        (counted.into_stale(), MatchFacet::Forgotten),
    ] {
        let matches = counts.predicate_matches(facet);
        assert_eq!(matches, PredicateMatches::unknown());
        assert_eq!(regime(matches), VectorRegime::ScanFiltered);
    }
    assert_eq!(planning_count_reads_on_this_thread(), store_reads);
}

pub fn build_facets(records: &ResidentSpaceRecords) {
    build_facets_with_keys(
        records,
        &crate::executor::resident_space_vectors::fixture::keys(),
    );
}

fn build_facets_with_keys(records: &ResidentSpaceRecords, keys: &dyn SubjectDataKeys) {
    let identity = records.identity();
    let writer = records.try_write(identity).unwrap();
    let mut job = writer.begin_facet_build(keys).unwrap().unwrap();
    drop(writer);
    while !job.step(NonZeroUsize::new(4).unwrap()).unwrap() {}
    let writer = records.try_write(identity).unwrap();
    assert!(writer.install_facet_build(job).unwrap());
}

#[test]
fn an_exact_selective_count_plans_the_deepened_beam_when_it_is_cheapest() {
    let rows = 10_000;
    let matches = 100;
    let stats = VectorAccessStats::new(
        AnnState::Ready {
            nodes: rows,
            tombstoned: 0,
        },
        VectorCosts::new(
            Some(Duration::from_millis(10)),
            Some(Duration::from_micros(1)),
            None,
        ),
        Duration::from_secs(30),
        NonZeroUsize::MIN,
    );
    let plan = |matches| {
        VectorAccess::plan(
            rows,
            &stats.with_admitted(AdmittedRows::Filtered {
                matches,
                tombstones: false,
            }),
            NonZeroUsize::MIN,
        )
    };
    let exact = plan(PredicateMatches::exactly(matches));
    assert_eq!(
        exact.regime(),
        VectorRegime::Deepened { extra_round: false }
    );
    assert_eq!(
        exact.path(),
        crate::query::VectorPath::Ann {
            ef: NonZeroUsize::new(100).unwrap()
        }
    );
    let bounded = plan(PredicateMatches::at_most(matches));
    assert_eq!(bounded.regime(), VectorRegime::OverMatches { matches });
}

fn encode_with_speaker(
    records: &ResidentSpaceRecords,
    placement: SpacePlacement,
    memory: Memory,
    speaker: &str,
    lsn: u64,
    keys: &dyn SubjectDataKeys,
) {
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{SourceContext, SourceContextParts};
    use brain_metadata::recovery::memory::{seal_encode_payloads, seal_encode_source_context};
    use brain_metadata::RowScope;
    use brain_storage::wal::payload::{EncodePayload, SpaceEncodePayload};

    let identity = records.identity();
    let memory_id = id(memory.slot);
    let scope = RowScope::new(NAMESPACE, identity.space());
    let text = "fixture";
    let subject = memory
        .subject
        .map(|subject| brain_metadata::tables::memory::MemorySubject::new(subject).unwrap());
    let sealed = seal_encode_payloads(
        Some(keys),
        scope,
        memory_id,
        subject,
        text,
        &memory.vector.unwrap(),
    )
    .unwrap();
    let source = SourceContext::new(
        SourceContextParts {
            creator: Some(SourceIdentity::new(speaker.to_owned()).unwrap()),
            created_at: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        text,
    )
    .unwrap();
    let request_id = RequestId::from((lsn as u128).to_be_bytes());
    let body = EncodePayload {
        sealed_source_context: seal_encode_source_context(
            Some(keys),
            scope,
            memory_id,
            subject,
            Some(&source),
        )
        .unwrap(),
        memory_id,
        request_id,
        space_id: identity.space(),
        namespace_id: NAMESPACE,
        session_id: SessionId(memory.session),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: memory.model,
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [1; 32],
        response_payload: Vec::new(),
        content_hash: None,
        created_at_unix_nanos: memory.at,
        subject: memory.subject.map(brain_core::SubjectId::to_bytes),
        tier: 2,
    };
    let encode = SpaceEncodePayload::new(identity, request_id, body).unwrap();
    records
        .try_write(identity)
        .unwrap()
        .resident()
        .commit_encode(placement, brain_storage::wal::Lsn(lsn), &encode, keys)
        .unwrap();
}

#[test]
fn a_restore_discards_and_rebuilds_the_facet_counts() {
    use crate::executor::resident_space_vectors::fixture::keys;
    use brain_core::TxnId;
    use brain_storage::wal::payload::{
        RestorePayload, SpaceTransactionOperation, SpaceTransactionPayload,
    };
    use brain_storage::wal::Lsn;

    let (records, _dir, placement) = resident_with_facets(&[], "fixture");
    let first = Memory::new(1, axis(1));
    let second = Memory::new(2, axis(1));
    encode_with_speaker(&records, placement, first, "Speaker", 1, &keys());
    encode_with_speaker(&records, placement, second, "Speaker", 2, &keys());
    build_facets(&records);
    let read = records.try_read(records.identity()).unwrap();
    let speaker = read.speaker_match_facet(" speaker ").unwrap();
    let forgotten = soft_forget(&records, placement, id(1), first.at + 1);
    assert_eq!(
        read.predicate_matches(speaker.into()),
        PredicateMatches::exactly(1)
    );
    let restore = RestorePayload {
        memory_id: id(1),
        request_id: RequestId::from([7; 16]),
        space_id: records.identity().space(),
        namespace_id: NAMESPACE,
    };
    let now = first.at + 2;
    let operation = SpaceTransactionOperation::restore(restore, [1; 32], now).unwrap();
    let group = SpaceTransactionPayload::new_group(
        records.identity(),
        TxnId(uuid::Uuid::from_bytes([7; 16])),
        now,
        vec![operation],
    )
    .unwrap();
    records
        .try_write(records.identity())
        .unwrap()
        .resident()
        .commit_transaction(placement, Lsn(forgotten.raw() + 1), &group, Some(&keys()))
        .unwrap();
    assert_eq!(
        read.predicate_matches(speaker.into()),
        PredicateMatches::unknown()
    );
    assert!(records.facet_counts_wanted());
    build_facets(&records);
    assert_eq!(
        read.predicate_matches(speaker.into()),
        PredicateMatches::exactly(2)
    );
}

#[test]
fn facet_counts_stay_exact_across_write_erase_and_hard_forget() {
    use std::sync::Arc;

    use brain_core::TxnId;
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_metadata::space_stats::StatsDimension;
    use brain_metadata::{
        GenerationRootKeys, GenerationSubjectErased, SubjectSweep, SubjectSweepLimit,
    };
    use brain_storage::wal::payload::{SpaceTransactionOperation, SpaceTransactionPayload};
    use brain_storage::wal::Lsn;

    use crate::executor::resident_space_vectors::fixture::ALICE;

    let (records, dir, placement) = resident_with_facets(&[], "fixture");
    let identity = records.identity();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let signer = LogSigner::generate().unwrap();
    let mut custody = GenerationKeystore::create(
        &dir.path().join("facet-test-custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .unwrap();
    let mut root = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let binding = root.mint_root().unwrap().binding();
    root.admit_payload_key(binding, None).unwrap();
    root.admit_payload_key(binding, Some(ALICE)).unwrap();

    let memory = |slot| Memory::new(slot, axis(1));
    let mut subject_memory = memory(2);
    subject_memory.subject = Some(ALICE);
    let keys = root.entity_keys(binding).unwrap();
    encode_with_speaker(&records, placement, memory(1), "Speaker", 1, &keys);
    build_facets_with_keys(&records, &keys);
    let read = records.try_read(identity).unwrap();
    let speaker = read.speaker_match_facet("speaker").unwrap();
    let StatsDimension::Day(day) = StatsDimension::day_of(memory(1).at) else {
        unreachable!()
    };
    let facets = [
        speaker,
        MatchFacet::Session(SessionId(memory(1).session)),
        MatchFacet::Day(day),
    ];
    let check = |members: &[MemoryId]| {
        for facet in facets {
            assert_eq!(
                read.predicate_matches(facet.into()),
                PredicateMatches::exactly(members.len() as u64)
            );
            let observed = read
                .with_phase_snapshot(std::convert::identity, |snapshot| {
                    snapshot.facet_matches(facet)
                })
                .unwrap();
            assert_eq!(observed.as_deref(), Some(members));
        }
    };
    check(&[id(1)]);
    encode_with_speaker(&records, placement, subject_memory, "Speaker", 2, &keys);
    encode_with_speaker(&records, placement, memory(3), "Speaker", 3, &keys);
    check(&[id(1), id(2), id(3)]);
    drop(keys);

    let destruction = root
        .destroy_subject_payload(&signer, binding, ALICE, memory(3).at / 1_000_000 + 1)
        .unwrap();
    let erased = GenerationSubjectErased::new(identity, ALICE, destruction.data_key()).unwrap();
    records
        .try_write(identity)
        .unwrap()
        .resident()
        .commit_with_records(placement, std::convert::identity, |db, txn| {
            let sweep = erased
                .sweep_record_step(
                    db,
                    &txn,
                    &root,
                    binding,
                    NAMESPACE,
                    SubjectSweepLimit::new(2).unwrap(),
                    Lsn(4),
                )
                .unwrap();
            assert!(matches!(sweep, SubjectSweep::Done(_)));
            assert_eq!(sweep.step().memories(), &[id(2)]);
            txn.commit().unwrap();
            Ok(())
        })
        .unwrap();
    check(&[id(1), id(3)]);

    let forget = ForgetPayload {
        memory_id: id(3),
        request_id: RequestId::from([9; 16]),
        space_id: identity.space(),
        namespace_id: NAMESPACE,
        mode: ForgetMode::Hard,
        reason: ForgetReason::ClientRequest,
    };
    let at = erased.erased_at_unix_nanos() + 1;
    let forget = SpaceTransactionOperation::forget(forget, [2; 32], at).unwrap();
    let transaction = SpaceTransactionPayload::new_group(
        identity,
        TxnId(uuid::Uuid::from_bytes([9; 16])),
        at,
        vec![forget],
    )
    .unwrap();
    records
        .try_write(identity)
        .unwrap()
        .resident()
        .commit_transaction(
            placement,
            Lsn(5),
            &transaction,
            Some(&root.entity_keys(binding).unwrap()),
        )
        .unwrap();
    check(&[id(1)]);
}
