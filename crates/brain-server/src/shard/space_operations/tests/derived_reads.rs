//! The derived-index ports of one space: hinted targets, queued work, link
//! plans over the warm memory index, entity vectors stored and admitted to
//! the warm entity index, and resolution by vector of one embedding model.

use brain_core::{SubjectId, VECTOR_DIM};
use brain_metadata::{AutoEdgePolicy, LinkStageOutcome, SpaceLinkPolicy};
use brain_ops::handlers::entity::EntityVectorResolve;
use brain_planner::executor::WarmState;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::{EntityGetRequest, EntityResolveRequest, ResolutionOutcomeWire};
use brain_workers::workers::space_entity_index::EntityVector;
use brain_workers::workers::SpaceDerivationPortError;
use brain_workers::SpaceLinkProposal;

use super::derivation::{encode, extracted_graph, target};
use super::*;

const SUBJECT: [u8; 16] = [9; 16];
const MODEL: [u8; 16] = [0x3C; 16];
const OTHER_MODEL: [u8; 16] = [0x3D; 16];
const ENTITY_VECTOR: [f32; VECTOR_DIM] = [0.5; VECTOR_DIM];

fn limit() -> NonZeroUsize {
    NonZeroUsize::new(16).unwrap()
}

fn subject_caller(fixture: &Fixture, identity: SpaceIdentity) -> RequestCaller {
    fixture.caller(identity, Some(SubjectId::from_bytes(SUBJECT)))
}

/// One memory of `identity` encoded at `lsn` by the subject.
async fn encode_in(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    slot: u64,
    lsn: u64,
) {
    let caller = subject_caller(fixture, identity);
    let request = RequestId::from([slot as u8; 16]);
    let intent = fixture.intent(identity, &caller, slot, request, 11);
    let write = glommio::spawn_local(owner.clone().persist_encode(caller, intent));
    let message = drain.recv_async().await.unwrap();
    deliver(message, owner, Lsn(lsn));
    write.await.unwrap();
}

/// `call`'s answer once the space's background seat, which a just-answered
/// write may still hold, is free.
async fn when_free<T, F, Fut>(mut call: F) -> Result<T, SpaceDerivationPortError>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, SpaceDerivationPortError>>,
{
    for _ in 0..100 {
        match call().await {
            Err(SpaceDerivationPortError::QueueFull { .. }) => {
                glommio::timer::sleep(Duration::from_millis(1)).await;
            }
            answered => return answered,
        }
    }
    panic!("the background seat never freed");
}

/// Similarity links only: the three nearest at cosine 0.5 or more.
fn similarity_only() -> SpaceLinkPolicy {
    SpaceLinkPolicy::new(Some(AutoEdgePolicy::new(3, 0.5).unwrap()), None)
}

#[test]
fn link_ports_plan_commit_and_clear_within_one_space() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let sibling = target(&fixture, fixture.sibling);
        let (one, two, three) = (fixture.memory(1), fixture.memory(2), fixture.memory(3));
        encode(&fixture, &owner, &drain, 1, 1).await;
        encode(&fixture, &owner, &drain, 2, 2).await;
        // The sibling's memory holds the same subject, model and vector.
        encode_in(&fixture, &owner, &drain, fixture.sibling, 3, 3).await;

        let targets = owner.clone().link_targets(limit()).await.unwrap();
        assert_eq!(targets.len(), 2, "{targets:?}");
        assert!(targets.contains(&first) && targets.contains(&sibling));
        assert_eq!(
            owner.clone().link_sources(first, limit()).await.unwrap(),
            [one, two]
        );
        assert_eq!(
            owner.clone().link_sources(sibling, limit()).await.unwrap(),
            [three]
        );

        let SpaceLinkProposal::Planned(batch) = owner
            .clone()
            .propose_links(first, vec![one, two], similarity_only())
            .await
            .unwrap()
        else {
            panic!("a two-row generation warms in one step and plans at once");
        };
        assert_eq!(batch.identity(), fixture.first);
        let planned: Vec<_> = batch
            .sources()
            .iter()
            .map(|links| {
                let peers: Vec<_> = links.similar().iter().map(|link| link.peer()).collect();
                (links.source(), links.auto(), peers)
            })
            .collect();
        assert_eq!(
            planned,
            [
                (one, LinkStageOutcome::Linked, vec![two]),
                (two, LinkStageOutcome::Linked, vec![one]),
            ],
            "only memories of the planned space are linked"
        );

        let commit = {
            let owner = owner.clone();
            glommio::spawn_local(async move {
                when_free(|| owner.clone().commit_links(first, batch.clone())).await
            })
        };
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(4));
        assert_eq!(commit.await.unwrap().settlements().len(), 2);
        assert!(owner
            .clone()
            .link_sources(first, limit())
            .await
            .unwrap()
            .is_empty());

        assert!(when_free(|| owner.clone().clear_link_hint(first))
            .await
            .unwrap());
        assert!(
            !when_free(|| owner.clone().clear_link_hint(sibling))
                .await
                .unwrap(),
            "a queued memory keeps its space's hint"
        );
        assert_eq!(
            owner.clone().link_targets(limit()).await.unwrap(),
            [sibling]
        );
        owner.close().await;
    });
}

async fn read(
    owner: &Arc<SpaceOperations>,
    caller: &RequestCaller,
    body: RequestBody,
) -> ResponseBody {
    let read = brain_ops::NativeSpaceRead::prepare(caller, body).unwrap();
    owner
        .clone()
        .read_space(caller.clone(), read)
        .await
        .unwrap()
}

fn resolve(entity_type_hint: u32) -> EntityVectorResolve {
    EntityVectorResolve::of(EntityResolveRequest {
        candidate_name: "Acme Corporation".into(),
        resolution_context: String::new(),
        entity_type_hint,
        allow_create: false,
        request_id: [1; 16],
        act_as: None,
    })
    .expect("a type-hinted resolve has an embedding tier")
}

#[test]
fn entity_vector_ports_store_admit_and_resolve_one_model_in_one_space() {
    let fixture = Fixture::new();
    run_on_shard(move || async move {
        let (owner, drain) = fixture.owner();
        let first = target(&fixture, fixture.first);
        let caller = subject_caller(&fixture, fixture.first);
        let sibling_caller = subject_caller(&fixture, fixture.sibling);
        encode(&fixture, &owner, &drain, 1, 1).await;
        assert!(owner
            .clone()
            .entity_vector_targets(limit())
            .await
            .unwrap()
            .is_empty());

        // A derivation that creates an entity marks the space.
        let derive = glommio::spawn_local(
            owner
                .clone()
                .commit_derivations(first, vec![(fixture.memory(1), extracted_graph())]),
        );
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(2));
        derive.await.unwrap();
        assert_eq!(
            owner.clone().entity_vector_targets(limit()).await.unwrap(),
            [first]
        );
        assert!(!owner
            .clone()
            .holds_entity_vectors(caller.clone())
            .await
            .unwrap());

        let load = when_free(|| owner.clone().entity_embed_load(first, limit()))
            .await
            .unwrap();
        assert_eq!(load.namespace_name(), NAMESPACE);
        let [candidate] = load.candidates() else {
            panic!("one queued entity: {:?}", load.candidates());
        };
        assert_eq!(candidate.spelling(), "Acme Corporation");
        let entity = candidate.entity();
        let vectors = vec![EntityVector::new(
            entity,
            candidate.spelling().to_owned(),
            candidate.sealed_under(),
            Box::new(ENTITY_VECTOR),
        )];
        let store = {
            let owner = owner.clone();
            glommio::spawn_local(async move {
                when_free(|| {
                    owner
                        .clone()
                        .store_entity_vectors(first, MODEL, vectors.clone())
                })
                .await
            })
        };
        let message = drain.recv_async().await.unwrap();
        deliver(message, &owner, Lsn(3));
        assert_eq!(store.await.unwrap(), 1);

        // The stored vector is in the generation's warm entity index.
        let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
        let published = owner.published(key, None).await.unwrap();
        assert_eq!(
            published.vectors().entity_state(),
            WarmState::Warming { rows: 1 }
        );
        drop(published);

        // A drained queue answers nothing and clears the hint.
        let load = when_free(|| owner.clone().entity_embed_load(first, limit()))
            .await
            .unwrap();
        assert!(load.candidates().is_empty());
        assert!(owner
            .clone()
            .entity_vector_targets(limit())
            .await
            .unwrap()
            .is_empty());
        assert!(owner
            .clone()
            .holds_entity_vectors(caller.clone())
            .await
            .unwrap());

        let ResponseBody::EntityGet(got) = read(
            &owner,
            &caller,
            RequestBody::EntityGet(EntityGetRequest {
                entity_id: entity.to_bytes(),
                act_as: None,
            }),
        )
        .await
        else {
            panic!("ENTITY_GET answers an entity");
        };
        let resolved = owner
            .clone()
            .resolve_entity_by_vector(
                caller.clone(),
                resolve(got.entity.entity_type_id),
                MODEL,
                Box::new(ENTITY_VECTOR),
            )
            .await
            .unwrap();
        assert_eq!(
            (resolved.outcome, resolved.tier, resolved.resolved_entity),
            (ResolutionOutcomeWire::Resolved, 3, entity.to_bytes())
        );

        // Vectors of another embedding model never answer.
        let other = owner
            .clone()
            .resolve_entity_by_vector(
                caller.clone(),
                resolve(got.entity.entity_type_id),
                OTHER_MODEL,
                Box::new(ENTITY_VECTOR),
            )
            .await
            .unwrap();
        assert_eq!(other.outcome, ResolutionOutcomeWire::NotFound);

        // The sibling space holds no vector and resolves nothing.
        assert!(!owner
            .clone()
            .holds_entity_vectors(sibling_caller.clone())
            .await
            .unwrap());
        let sibling = owner
            .clone()
            .resolve_entity_by_vector(
                sibling_caller,
                resolve(got.entity.entity_type_id),
                MODEL,
                Box::new(ENTITY_VECTOR),
            )
            .await
            .unwrap();
        assert_eq!(sibling.outcome, ResolutionOutcomeWire::NotFound);
        owner.close().await;
    });
}
