use brain_metadata::CommittedObject;
use brain_protocol::ops::memory::{RecallTraceVectorPath, RecallTraceVectorRegime};
use brain_protocol::{ForgetMode, ForgetRequest, RecallResponseFrame, RequestBody, ResponseBody};
use brain_workers::workers::DerivationMemberOutcome;

use super::disk_ivf_build::{distinct_vector, encode_vector, run_until_complete};
use super::isolation::{recall_context, recall_request};
use super::*;

const MEMORIES: u64 = 32;
const CUE: &str = "zephyr quokka marimba";
/// The memories the test cites: slots `1..=CITED`.
const CITED: u64 = 2;

/// Slot `slot`'s embedding: each cited memory leans toward the cue, the first more, so a
/// scan of the whole space sets the cited memories apart from the rest; every other memory
/// points its own way. The fixture embedder answers every cue with `VECTOR`.
fn embedding(slot: u64) -> [f32; brain_core::VECTOR_DIM] {
    let lean = if slot <= CITED {
        4.0 - slot as f32 * 0.25
    } else {
        0.0
    };
    let norm = VECTOR.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
    let mut vector = distinct_vector(slot);
    vector
        .iter_mut()
        .zip(VECTOR)
        .for_each(|(lane, toward)| *lane += lean * toward / norm);
    let norm = vector.iter().map(|lane| lane * lane).sum::<f32>().sqrt();
    vector.map(|lane| lane / norm)
}

fn measured_owner(fixture: &Fixture) -> (Arc<SpaceOperations>, flume::Receiver<WalAppendMessage>) {
    let (owner, drain) = fixture.owner();
    // Keep the scan and the sparse seek comparable across real read samples.
    for _ in 0..1_000 {
        owner.vector_costs.record_exact(Duration::from_millis(5), 1);
    }
    (owner, drain)
}

async fn cite(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    slot: u64,
    lsn: u64,
) -> Vec<EntityId> {
    let target = derivation::target(fixture, fixture.first);
    let member = AssertionFixture::ORGANIZATION
        .load(owner, target, fixture.memory(slot))
        .await;
    let (outcomes, _, next_lsn) =
        derivation::commit_until_settled(owner, drain, target, vec![member], lsn).await;
    assert_eq!(next_lsn, lsn + 1);
    let [DerivationMemberOutcome::Committed(committed)] = outcomes.as_slice() else {
        panic!("the memory's derivation must commit: {outcomes:?}");
    };
    committed
        .objects()
        .objects()
        .iter()
        .filter_map(|object| match object {
            CommittedObject::EntityCreated { id, name, .. }
                if name == AssertionFixture::ORGANIZATION.referent =>
            {
                Some(*id)
            }
            _ => None,
        })
        .collect()
}

async fn forget(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    mode: ForgetMode,
    lsn: u64,
) {
    let caller = RequestCaller::from_scope(
        fixture.first.space(),
        [7; 16],
        [8; 16],
        NAMESPACE.into(),
        brain_metadata::api_keys::bits::FULL,
    )
    .with_operation_key(*uuid::Uuid::now_v7().as_bytes());
    let operation = brain_ops::NativeSingleOperation::prepare(
        &caller,
        RequestBody::Forget(ForgetRequest {
            memory_id: fixture.memory(1).raw(),
            mode,
            txn_id: None,
            act_as: None,
        }),
    )
    .unwrap();
    let write = glommio::spawn_local(owner.clone().single_operation(caller, operation));
    deliver(drain.recv_async().await.unwrap(), owner, Lsn(lsn));
    let ResponseBody::Forget(receipt) = write.await.unwrap() else {
        panic!("FORGET must answer with its receipt");
    };
    assert!(!receipt.was_already_forgotten);
    assert_eq!(receipt.restore_until.is_some(), mode == ForgetMode::Soft);
}

async fn assert_scan_parity(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    ctx: &brain_ops::OpsContext,
    entity: EntityId,
    members: u64,
    live_slots: &[u64],
) {
    let mut request = recall_request(None);
    request.cue_text = CUE.into();
    request.entity = Some(entity.to_bytes());
    request.trace = true;
    request.max_results = MEMORIES as u32;
    let mut scan = request.clone();
    scan.entity = None;
    let caller = fixture.caller(fixture.first, None);
    let clock = brain_telemetry::StageClock::start();
    let read = |request| {
        Box::pin(owner.clone().recall(
            caller.clone(),
            request,
            brain_protocol::envelope::ServerRequestId(1),
            ctx,
            Instant::now() + Duration::from_secs(10),
            &clock,
            None,
        ))
    };
    let indexed = read(request).await.unwrap();
    let scanned = read(scan).await.unwrap();
    for (frame, regime) in [
        (&indexed, RecallTraceVectorRegime::OverMatches),
        (&scanned, RecallTraceVectorRegime::Unfiltered),
    ] {
        assert_eq!(frame.degraded, None);
        let trace = frame.trace.as_ref().unwrap();
        let [space] = trace.space_reads.as_slice() else {
            panic!("one scoped recall must trace one space read");
        };
        let plan = space.planned.unwrap();
        assert_eq!(plan.path, RecallTraceVectorPath::Exact);
        assert_eq!(plan.regime, regime, "live slots {live_slots:?}, {plan:?}");
        if regime == RecallTraceVectorRegime::OverMatches {
            assert_eq!(plan.rows, Some(members));
            assert_eq!(space.rows_visited, Some(members));
        }
    }

    let ranked = |frame: &RecallResponseFrame| {
        frame
            .memories
            .iter()
            .map(|memory| (memory.memory_id, memory.similarity_score))
            .collect::<Vec<_>>()
    };
    let expected: Vec<_> = live_slots
        .iter()
        .map(|slot| fixture.memory(*slot).raw())
        .collect();
    let mut filtered_scan = ranked(&scanned);
    filtered_scan.retain(|(id, _)| expected.contains(id));
    let ranked_hits = ranked(&indexed);
    assert_eq!(ranked_hits, filtered_scan);
    let mut actual: Vec<_> = ranked_hits.into_iter().map(|(id, _)| id).collect();
    actual.sort_unstable();
    assert_eq!(actual, expected);
}

#[test]
fn entity_filtered_recall_matches_a_scan_as_citations_change_and_after_reopen() {
    let fixture = Fixture::with_assertion_schema();
    run_until_complete(move || async move {
        let (owner, drain) = measured_owner(&fixture);
        let ctx = recall_context(&fixture);
        let subject = SubjectId::from_bytes([9; 16]);
        for slot in 1..=MEMORIES {
            encode_vector(
                &fixture,
                &owner,
                &drain,
                (slot, Some(subject)),
                embedding(slot),
            )
            .await;
        }
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        planning_builds_settled(&owner, key).await;
        let mut lsn = MEMORIES + 1;
        let created = cite(&fixture, &owner, &drain, 1, lsn).await;
        let [entity] = created.as_slice() else {
            panic!("one entity is created for the cited organization: {created:?}");
        };
        assert_scan_parity(&fixture, &owner, &ctx, *entity, 1, &[1]).await;

        lsn += 1;
        assert!(cite(&fixture, &owner, &drain, 2, lsn).await.is_empty());
        assert_scan_parity(&fixture, &owner, &ctx, *entity, 2, &[1, 2]).await;

        lsn += 1;
        forget(&fixture, &owner, &drain, ForgetMode::Soft, lsn).await;
        assert_scan_parity(&fixture, &owner, &ctx, *entity, 2, &[2]).await;

        lsn += 1;
        let restore = glommio::spawn_local(owner.clone().restore_memory(
            NAMESPACE.into(),
            fixture.first.space(),
            fixture.memory(1),
        ));
        deliver(drain.recv_async().await.unwrap(), &owner, Lsn(lsn));
        assert_eq!(
            restore.await.unwrap(),
            brain_ops::AdminRestoreOutcome::Restored
        );
        planning_builds_settled(&owner, key).await;
        assert_scan_parity(&fixture, &owner, &ctx, *entity, 2, &[1, 2]).await;

        lsn += 1;
        forget(&fixture, &owner, &drain, ForgetMode::Hard, lsn).await;
        // The archived citation remains counted until reclamation.
        assert_scan_parity(&fixture, &owner, &ctx, *entity, 2, &[2]).await;
        owner.close().await;

        let (reopened, _drain) = measured_owner(&fixture);
        reopened
            .published(key, JobClass::Foreground, None)
            .await
            .unwrap();
        planning_builds_settled(&reopened, key).await;
        assert_scan_parity(&fixture, &reopened, &ctx, *entity, 2, &[2]).await;
        reopened.close().await;
    });
}
