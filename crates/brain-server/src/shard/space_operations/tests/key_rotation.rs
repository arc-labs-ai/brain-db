//! Rotating an exact space's root key: one synced record re-keys the
//! space's name tags at its position, every name, alias and memory stays
//! readable live and after a restart, and no other space's key moves. A
//! generation that opens with a rotation still staged settles it before it
//! serves: activated when its tags are on it, abandoned when no record
//! reached them.

use brain_crypto::{
    KeystoreError, RotationCompletion, RotationId, RotationTagKeys, StagedRotation,
};
use brain_metadata::entity::ops::entity_resolve_canonical_all_types;
use brain_metadata::entity::rotation::{
    RotationApplied, RotationTurns, SpaceKeyCustody, SpaceKeyRotationError, StagedSpaceKeyRotation,
};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::test_support::durable_wal_position;
use brain_metadata::GenerationCredentialRoute;
use brain_metadata::{RowScope, SubjectDataKeys};
use brain_ops::error::BackpressureCause;
use brain_ops::DispatchOutcome;
use brain_protocol::{
    EncodeRequest, EntityCreateRequest, EntityResolveRequest, EntityTypeListRequest,
    MemoryInspectRequest, RecallResponseFrame, RequestBody, ResolutionOutcomeWire, ResponseBody,
    RetrieverNameWire,
};
use brain_storage::wal::payload::SpaceKeyRotationPayload;
use brain_storage::wal::DurableLsn;
use brain_workers::workers::DerivationMemberOutcome;

use super::super::super::{ShardHandle, ShardJoiner, ShardSpawnConfig};
use super::derivation::{commit_until_settled, encode, target};
use super::*;

const SUBJECT: SubjectId = SubjectId::from_bytes([9; 16]);
const ROTATED_AT: u64 = 1_700_000_000_000_000_000;

/// A rotation deadline no test reaches.
fn rotation_deadline() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

fn subject_caller(fixture: &Fixture, identity: SpaceIdentity) -> RequestCaller {
    fixture.caller(identity, Some(SUBJECT))
}

/// The root generation and the staged rotation of `identity` as a cold open
/// finds them.
fn root_of(fixture: &Fixture, identity: SpaceIdentity) -> (u32, Option<StagedRotation>) {
    fixture.stored(identity, |_, keys, binding| {
        (
            keys.root_generation(binding).unwrap(),
            keys.staged_rotation(),
        )
    })
}

/// The entities `name` resolves to in the published space at `key`.
async fn named(owner: &Arc<SpaceOperations>, key: SlotKey, name: &str) -> Vec<EntityId> {
    let read = owner
        .published(key, JobClass::Foreground, None)
        .await
        .unwrap()
        .read()
        .unwrap();
    read.records()
        .with_scoped_snapshot(unavailable, |txn, scope| {
            entity_resolve_canonical_all_types(txn, read.keys(), scope, name).map_err(unavailable)
        })
        .unwrap()
}

/// The text of `memory` as `caller` inspects it.
async fn inspected(
    owner: &Arc<SpaceOperations>,
    caller: &RequestCaller,
    memory: MemoryId,
) -> String {
    owner
        .clone()
        .inspect(
            caller.clone(),
            MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: memory.raw(),
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: None,
            },
        )
        .await
        .unwrap()
        .text
}

/// Rotate `identity`'s key through the owner's lane, its record synced at
/// `lsn`.
async fn rotate(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
    identity: SpaceIdentity,
    lsn: u64,
) -> RotationApplied {
    let task = glommio::spawn_local({
        let owner = Arc::clone(owner);
        let namespace = fixture.namespace;
        async move {
            owner
                .rotate_space_key(namespace, identity.space(), rotation_deadline())
                .await
        }
    });
    let message = drain.recv_async().await.unwrap();
    let [record] = message.records.as_slice() else {
        panic!("a key rotation issues one WAL record");
    };
    assert_eq!(record.kind, WalRecordKind::SpaceKeyRotation);
    let payload = SpaceKeyRotationPayload::from_wal_record(record).unwrap();
    assert_eq!(payload.identity(), identity);
    assert_eq!(payload.local_namespace(), fixture.namespace);
    deliver(message, owner, Lsn(lsn));
    task.await.unwrap().applied().clone()
}

/// ENCODE memory 1 into the first space and derive its person, "Priya
/// Nair", from it. Answers the entity and the next free LSN.
async fn derive_person(
    fixture: &Fixture,
    owner: &Arc<SpaceOperations>,
    drain: &flume::Receiver<WalAppendMessage>,
) -> (EntityId, u64) {
    let first = target(fixture, fixture.first);
    encode(fixture, owner, drain, 1, 2).await;
    let member = AssertionFixture::PERSON
        .load(owner, first, fixture.memory(1))
        .await;
    let (outcomes, _, lsn) = commit_until_settled(owner, drain, first, vec![member], 3).await;
    assert!(
        matches!(outcomes.as_slice(), [DerivationMemberOutcome::Committed(_)]),
        "{outcomes:?}"
    );
    let key = SlotKey::new(fixture.namespace, fixture.first.space()).unwrap();
    let [person] = named(owner, key, "Priya Nair").await[..] else {
        panic!("the derived person is named once");
    };
    (person, lsn)
}

fn first_key(fixture: &Fixture) -> SlotKey {
    SlotKey::new(fixture.namespace, fixture.first.space()).unwrap()
}

#[test]
fn a_rotated_space_key_keeps_derived_names_and_memories_readable_after_reopen() {
    let fixture = Arc::new(Fixture::with_assertion_schema());
    let probe = Arc::clone(&fixture);
    run_on_shard(move || async move {
        let fixture = probe;
        let (owner, drain) = fixture.owner();
        let caller = subject_caller(&fixture, fixture.first);
        let (person, lsn) = derive_person(&fixture, &owner, &drain).await;
        assert!(terms_cover_records(&owner, first_key(&fixture)).await);

        let rotated = rotate(&fixture, &owner, &drain, fixture.first, lsn).await;
        let RotationApplied::Rotated { rotated, tags } = rotated else {
            panic!("the space's key rotates: {rotated:?}");
        };
        assert!(
            terms_cover_records(&owner, first_key(&fixture)).await,
            "a key rotation keeps the term rows covering the records"
        );
        assert_eq!((rotated.from_generation, rotated.to_generation), (1, 2));
        assert!(tags.rewritten > 0, "the person's tags are re-keyed");
        assert_eq!(
            named(&owner, first_key(&fixture), "Priya Nair").await,
            [person]
        );
        assert_eq!(inspected(&owner, &caller, fixture.memory(1)).await, TEXT);
        owner.close().await;

        let (reopened, _drain) = fixture.owner();
        assert_eq!(
            named(&reopened, first_key(&fixture), "Priya Nair").await,
            [person]
        );
        assert_eq!(inspected(&reopened, &caller, fixture.memory(1)).await, TEXT);
        reopened.close().await;
    });
    assert_eq!(root_of(&fixture, fixture.first), (2, None));
    assert_eq!(
        root_of(&fixture, fixture.sibling),
        (1, None),
        "the sibling space keeps its key"
    );
}

#[test]
fn a_rotation_that_cannot_start_by_its_deadline_is_refused_and_the_space_keeps_its_key() {
    let fixture = Arc::new(Fixture::with_assertion_schema());
    let probe = Arc::clone(&fixture);
    run_on_shard(move || async move {
        let fixture = probe;
        let (owner, drain) = fixture.owner();
        let caller = subject_caller(&fixture, fixture.first);

        let request = RequestId::from([1; 16]);
        let intent = fixture.intent(fixture.first, &caller, 1, request, 11);
        let held = glommio::spawn_local(owner.clone().persist_encode(caller.clone(), intent));
        let message = drain.recv_async().await.unwrap();

        let refused = owner
            .rotate_space_key(
                fixture.namespace,
                fixture.first.space(),
                Instant::now() + Duration::from_millis(50),
            )
            .await
            .unwrap_err();
        assert!(
            matches!(
                refused,
                OpError::SpaceWriteBackpressure {
                    cause: BackpressureCause::QueueDeadline,
                    ..
                }
            ),
            "a rotation behind a held write past its deadline: {refused:?}"
        );

        deliver(message, &owner, Lsn(1));
        held.await.unwrap();
        assert!(
            matches!(drain.try_recv(), Err(flume::TryRecvError::Empty)),
            "the refused rotation logged nothing"
        );
        owner.close().await;
    });
    assert_eq!(root_of(&fixture, fixture.first), (1, None));
}

#[test]
fn a_rotation_interleaved_with_concurrent_writes_keeps_every_write_readable() {
    const WRITES: u64 = 8;
    let fixture = Arc::new(Fixture::with_assertion_schema());
    let probe = Arc::clone(&fixture);
    run_on_shard(move || async move {
        let fixture = probe;
        let (owner, drain) = fixture.owner();
        let caller = subject_caller(&fixture, fixture.first);
        let (person, mut lsn) = derive_person(&fixture, &owner, &drain).await;

        let write = |slot: u64| {
            let request = RequestId::from([slot as u8; 16]);
            let intent = fixture.intent(fixture.first, &caller, slot, request, 11);
            glommio::spawn_local(owner.clone().persist_encode(caller.clone(), intent))
        };
        let mut writes: Vec<_> = (2..2 + WRITES / 2).map(write).collect();
        let rotation = glommio::spawn_local({
            let owner = Arc::clone(&owner);
            let namespace = fixture.namespace;
            let space = fixture.first.space();
            async move {
                owner
                    .rotate_space_key(namespace, space, rotation_deadline())
                    .await
            }
        });
        writes.extend((2 + WRITES / 2..2 + WRITES).map(write));

        let mut rotation_at = None;
        let mut delivered = 0;
        while delivered < WRITES + 1 {
            let message = drain.recv_async().await.unwrap();
            let lsns: Vec<DurableLsn> = message
                .records
                .iter()
                .map(|record| {
                    if record.kind == WalRecordKind::SpaceKeyRotation {
                        rotation_at = Some(lsn);
                    }
                    lsn += 1;
                    DurableLsn::fixture(Lsn(lsn - 1))
                })
                .collect();
            delivered += lsns.len() as u64;
            WalReplyDisposition::for_records(&message.records).complete(
                &owner.watermark,
                message.reply,
                Ok(lsns),
            );
        }
        assert!(
            rotation_at.is_some(),
            "the rotation is logged among the writes"
        );
        for written in writes {
            written.await.unwrap();
        }
        assert!(
            matches!(
                rotation.await.map(|rotation| rotation.applied().clone()),
                Ok(RotationApplied::Rotated { .. })
            ),
            "the rotation applies between the writes"
        );

        let check = |owner: Arc<SpaceOperations>| {
            let (fixture, caller) = (&fixture, &caller);
            async move {
                assert_eq!(
                    named(&owner, first_key(fixture), "Priya Nair").await,
                    [person]
                );
                for slot in 1..2 + WRITES {
                    assert_eq!(
                        inspected(&owner, caller, fixture.memory(slot)).await,
                        TEXT,
                        "memory {slot} opens after the rotation"
                    );
                }
            }
        };
        check(Arc::clone(&owner)).await;
        owner.close().await;
        let (reopened, _drain) = fixture.owner();
        check(Arc::clone(&reopened)).await;
        reopened.close().await;
    });
    assert_eq!(root_of(&fixture, fixture.first), (2, None));
}

/// A custody whose activation stops after the tags commit, as a crash
/// between the store's commit and the keystore's activation does.
struct StopsBeforeActivation<'a>(&'a dyn SpaceKeyCustody);

impl SpaceKeyCustody for StopsBeforeActivation<'_> {
    fn scope(&self) -> RowScope {
        self.0.scope()
    }
    fn turns(&self) -> &RotationTurns {
        self.0.turns()
    }
    fn stage(&self) -> Result<StagedRotation, KeystoreError> {
        self.0.stage()
    }
    fn staged(&self) -> Option<StagedRotation> {
        self.0.staged()
    }
    fn active_generation(&self) -> Option<u32> {
        self.0.active_generation()
    }
    fn tag_keys(&self, rotation: RotationId, to: u32) -> Result<RotationTagKeys, KeystoreError> {
        self.0.tag_keys(rotation, to)
    }
    fn activate(
        &self,
        _rotation: RotationId,
        _to: u32,
        publish: &mut dyn FnMut() -> Result<(), SpaceKeyRotationError>,
    ) -> Result<RotationCompletion, SpaceKeyRotationError> {
        publish()?;
        Err(KeystoreError::State {
            path: "simulated crash".into(),
            source: std::io::Error::other("simulated crash"),
        }
        .into())
    }
    fn abandon(&self, rotation: RotationId) -> Result<bool, KeystoreError> {
        self.0.abandon(rotation)
    }
    fn drop_retired(&self) {
        self.0.drop_retired();
    }
    fn mentions(&self) -> &dyn SubjectDataKeys {
        self.0.mentions()
    }
}

/// Stage a rotation of `identity`'s key outside any lane, as a crash leaves
/// one; with `apply`, also apply its record at the generation's next
/// position, stopping before the activation.
fn crash_mid_rotation(fixture: &Fixture, identity: SpaceIdentity, apply: bool) -> StagedRotation {
    let binding = fixture.stored(identity, |_, _, binding| binding);
    let custody = CustodyCache::new(Some(Arc::clone(&fixture.keys)))
        .existing(fixture.namespace, &fixture.paths)
        .unwrap();
    let keys = custody
        .read_keys(identity, binding, NonZeroUsize::MIN)
        .unwrap();
    let rotation = GenerationKeyCustody::new(&custody, &keys);
    let staged = StagedSpaceKeyRotation::stage(&rotation).unwrap();
    if apply {
        let db = MetadataDb::open(fixture.frame_paths(identity).records()).unwrap();
        let position =
            durable_wal_position(&db, RowScope::new(fixture.namespace, identity.space()));
        let crashed = staged
            .logged(position, ROTATED_AT)
            .apply(&db, &StopsBeforeActivation(&rotation))
            .unwrap_err();
        assert!(
            matches!(crashed, SpaceKeyRotationError::ActivationPending { .. }),
            "{crashed:?}"
        );
    }
    rotation.staged().expect("the rotation stays staged")
}

#[test]
fn a_rotation_staged_but_never_logged_is_abandoned_when_its_space_opens() {
    let fixture = Arc::new(Fixture::with_assertion_schema());
    let probe = Arc::clone(&fixture);
    let person = std::sync::Mutex::new(None);
    let seeded = Arc::new(person);
    let seeding = Arc::clone(&seeded);
    run_on_shard(move || async move {
        let (owner, drain) = probe.owner();
        let (person, _) = derive_person(&probe, &owner, &drain).await;
        *seeding.lock().unwrap() = Some(person);
        owner.close().await;
    });
    let person = seeded.lock().unwrap().unwrap();
    let staged = crash_mid_rotation(&fixture, fixture.first, false);
    assert_eq!(root_of(&fixture, fixture.first), (1, Some(staged)));

    let probe = Arc::clone(&fixture);
    run_on_shard(move || async move {
        let fixture = probe;
        let (owner, drain) = fixture.owner();
        assert_eq!(
            named(&owner, first_key(&fixture), "Priya Nair").await,
            [person]
        );
        let rotated = rotate(&fixture, &owner, &drain, fixture.first, 100).await;
        assert!(
            matches!(rotated, RotationApplied::Rotated { .. }),
            "a later rotation runs once the stale one is abandoned: {rotated:?}"
        );
        assert_eq!(
            named(&owner, first_key(&fixture), "Priya Nair").await,
            [person]
        );
        owner.close().await;
    });
    let (generation, staged) = root_of(&fixture, fixture.first);
    assert!(generation >= 2, "{generation}");
    assert_eq!(staged, None);
}

#[test]
fn a_rotation_applied_but_not_activated_activates_when_its_space_opens() {
    let fixture = Arc::new(Fixture::with_assertion_schema());
    let probe = Arc::clone(&fixture);
    let seeded = Arc::new(std::sync::Mutex::new(None));
    let seeding = Arc::clone(&seeded);
    run_on_shard(move || async move {
        let (owner, drain) = probe.owner();
        let (person, _) = derive_person(&probe, &owner, &drain).await;
        *seeding.lock().unwrap() = Some(person);
        owner.close().await;
    });
    let person = seeded.lock().unwrap().unwrap();
    let staged = crash_mid_rotation(&fixture, fixture.first, true);
    assert_eq!(root_of(&fixture, fixture.first), (1, Some(staged)));

    let probe = Arc::clone(&fixture);
    run_on_shard(move || async move {
        let fixture = probe;
        let (owner, _drain) = fixture.owner();
        let caller = subject_caller(&fixture, fixture.first);
        assert_eq!(
            named(&owner, first_key(&fixture), "Priya Nair").await,
            [person]
        );
        assert_eq!(inspected(&owner, &caller, fixture.memory(1)).await, TEXT);
        owner.close().await;
    });
    assert_eq!(
        root_of(&fixture, fixture.first),
        (staged.to_generation, None)
    );
    assert_eq!(root_of(&fixture, fixture.sibling), (1, None));
}

// ---------------------------------------------------------------------------
// Over the shard: ENTITY_CREATE with aliases, rotate, restart.
// ---------------------------------------------------------------------------

fn spawn(root: &std::path::Path, keys: &Arc<KeystoreKeySources>) -> (ShardHandle, ShardJoiner) {
    let mut config = ShardSpawnConfig::new(root, Arc::new(NativeFixtureEmbedder::default()))
        .with_fixture_key_sources()
        .with_generation_custody(Some(Arc::clone(keys)))
        .with_fixture_extractor_drain_disabled();
    config.rerank.enabled = false;
    spawn_fixture_shard(config).unwrap()
}

async fn stop(handle: ShardHandle, joiner: ShardJoiner) {
    drop(handle);
    tokio::task::spawn_blocking(move || joiner.join())
        .await
        .unwrap()
        .unwrap();
}

async fn dispatch(
    handle: &ShardHandle,
    request: RequestBody,
    caller: &RequestCaller,
) -> ResponseBody {
    match handle
        .dispatch_op(request, caller.clone(), tracing::Span::none())
        .await
    {
        Ok(DispatchOutcome::Single(body)) => body,
        Ok(_) => panic!("one response"),
        Err(error) => panic!("{error}"),
    }
}

async fn resolved(handle: &ShardHandle, caller: &RequestCaller, ty: u32, name: &str) -> [u8; 16] {
    let ResponseBody::EntityResolve(answer) = dispatch(
        handle,
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: name.into(),
            resolution_context: String::new(),
            entity_type_hint: ty,
            allow_create: false,
            act_as: None,
        }),
        caller,
    )
    .await
    else {
        panic!("ENTITY_RESOLVE answers a resolution");
    };
    assert_eq!(
        answer.outcome,
        ResolutionOutcomeWire::Resolved,
        "{name}: {answer:?}"
    );
    answer.resolved_entity
}

async fn memory_text(handle: &ShardHandle, caller: &RequestCaller, memory: u128) -> String {
    let ResponseBody::MemoryInspect(inspected) = dispatch(
        handle,
        RequestBody::MemoryInspect(MemoryInspectRequest {
            limit: None,
            cursors: Default::default(),
            trace: false,
            memory_id: memory,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: None,
        }),
        caller,
    )
    .await
    else {
        panic!("MEMORY_INSPECT answers the memory");
    };
    inspected.text
}

async fn encoded(handle: &ShardHandle, caller: &RequestCaller) -> u128 {
    let ResponseBody::Encode(inserted) = dispatch(
        handle,
        RequestBody::Encode(EncodeRequest {
            source_context: Some(source_context_at(81)),
            text: TEXT.into(),
            session_id: 9,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        }),
        caller,
    )
    .await
    else {
        panic!("ENCODE answers its memory");
    };
    inserted.memory_id
}

/// Declare the space's `Person` type and answer its id.
async fn declare_person(
    handle: &ShardHandle,
    schema_admin: &RequestCaller,
    creator: &RequestCaller,
) -> u32 {
    let ResponseBody::SchemaUpload(declared) = dispatch(
        handle,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: format!("namespace {NAMESPACE}\ndefine entity_type Person {{}}\n"),
            dry_run: false,
            act_as: None,
            scope: brain_protocol::SchemaScope::Space,
        }),
        schema_admin,
    )
    .await
    else {
        panic!("SCHEMA_UPLOAD answers its validation");
    };
    assert!(declared.validation_errors.is_empty(), "{declared:?}");
    let ResponseBody::EntityTypeList(types) = dispatch(
        handle,
        RequestBody::EntityTypeList(EntityTypeListRequest {
            limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
            cursor: Vec::new(),
            act_as: None,
        }),
        creator,
    )
    .await
    else {
        panic!("ENTITY_TYPE_LIST answers a type list");
    };
    types
        .items
        .iter()
        .find(|item| item.type_qname.ends_with(":Person"))
        .unwrap()
        .entity_type_id
}

/// Create the person `name` with `aliases`, answering its id.
async fn created_person(
    handle: &ShardHandle,
    creator: &RequestCaller,
    person: u32,
    name: String,
    aliases: Vec<String>,
) -> [u8; 16] {
    let ResponseBody::EntityCreate(created) = dispatch(
        handle,
        RequestBody::EntityCreate(EntityCreateRequest {
            entity_type_id: person,
            canonical_name: name,
            aliases,
            attributes_blob: Vec::new(),
            session_id: 9,
            act_as: None,
        }),
        creator,
    )
    .await
    else {
        panic!("ENTITY_CREATE answers an entity id");
    };
    created.entity_id
}

/// The provider route the space's credential is registered under.
fn credential_route() -> GenerationCredentialRoute<'static> {
    GenerationCredentialRoute::new(
        CredentialPurpose::Embedding,
        ProviderKind::OpenAi,
        "fixture",
        "https://fixture.invalid/v1",
        "fixture-embedding",
    )
}

/// Run `use_root` over the stored root keys of `identity`, as a cold open
/// of the namespace keystore finds them.
fn with_root<T>(
    keys: &KeystoreKeySources,
    paths: &NamespacePaths,
    identity: SpaceIdentity,
    use_root: impl FnOnce(&mut GenerationRootKeys<'_, Arc<FileReplica>>) -> T,
) -> T {
    let (_, mut keystore, ring) = keys
        .open_generation_custody_existing(paths)
        .unwrap()
        .into_parts();
    use_root(&mut GenerationRootKeys::new(identity, &mut keystore, &ring).unwrap())
}

/// A semantic recall of the space's memory text, as `caller`.
async fn recalled(handle: &ShardHandle, caller: &RequestCaller) -> RecallResponseFrame {
    let mut request = super::isolation::recall_request(None);
    request.include_text = true;
    let ResponseBody::Recall(recall) = dispatch(handle, RequestBody::Recall(request), caller).await
    else {
        panic!("RECALL answers its memories");
    };
    recall
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_rotated_space_key_keeps_created_names_aliases_and_memories_readable_across_a_restart() {
    let fixture = Fixture::new();
    let binding = fixture.stored(fixture.first, |_, _, binding| binding);
    let creator = fixture.caller(fixture.first, Some(SUBJECT));
    let mut schema_admin = fixture.first_party_caller(fixture.first);
    schema_admin.permissions |= brain_metadata::api_keys::bits::SCHEMA_UPLOAD;
    let neighbour = fixture.caller(fixture.sibling, Some(SUBJECT));
    let Fixture {
        _root: dir,
        stores,
        keys,
        namespace,
        paths,
        first,
        ..
    } = fixture;
    drop(stores);
    let (root, keys) = (dir.path(), &keys);
    let sealed = with_root(keys, &paths, first, |root_keys| {
        root_keys
            .admit_space_credential_key(binding)
            .unwrap()
            .seal(credential_route(), b"synthetic-provider-key")
            .unwrap()
    });

    let (handle, joiner) = spawn(root, keys);
    let person = declare_person(&handle, &schema_admin, &creator).await;
    let memory = encoded(&handle, &creator).await;
    let neighbour_memory = encoded(&handle, &neighbour).await;
    let entity = created_person(
        &handle,
        &creator,
        person,
        "Priya Raman".into(),
        vec!["P. Raman".into()],
    )
    .await;
    assert_eq!(
        resolved(&handle, &creator, person, "P. Raman").await,
        entity
    );

    let rotated = handle
        .rotate_space_key(namespace, first.space(), rotation_deadline())
        .await
        .map(|rotation| rotation.applied().clone());
    assert!(
        matches!(rotated, Ok(RotationApplied::Rotated { .. })),
        "{rotated:?}"
    );
    assert_eq!(
        resolved(&handle, &creator, person, "Priya Raman").await,
        entity
    );
    assert_eq!(
        resolved(&handle, &creator, person, "P. Raman").await,
        entity
    );
    stop(handle, joiner).await;

    let (handle, joiner) = spawn(root, keys);
    assert_eq!(
        resolved(&handle, &creator, person, "Priya Raman").await,
        entity
    );
    assert_eq!(
        resolved(&handle, &creator, person, "P. Raman").await,
        entity
    );
    assert_eq!(memory_text(&handle, &creator, memory).await, TEXT);
    assert_eq!(
        memory_text(&handle, &neighbour, neighbour_memory).await,
        TEXT
    );
    let recall = recalled(&handle, &creator).await;
    let hit = recall
        .memories
        .iter()
        .find(|hit| hit.memory_id == memory)
        .unwrap_or_else(|| panic!("the rotated space recalls its memory: {recall:?}"));
    assert_eq!(hit.text, TEXT);
    assert!(
        hit.contributing_retrievers
            .contains(&RetrieverNameWire::Semantic),
        "the memory's vector answers the cue: {hit:?}"
    );
    stop(handle, joiner).await;

    assert_eq!(root_of_paths(keys, &paths, first, binding), 2);
    let opened = with_root(keys, &paths, first, |root_keys| {
        root_keys
            .open_space_credential_key(binding)
            .unwrap()
            .open(credential_route(), &sealed)
            .unwrap()
    });
    assert_eq!(&*opened, b"synthetic-provider-key");
}

/// The root generation of `identity` as a cold open finds it.
fn root_of_paths(
    keys: &KeystoreKeySources,
    paths: &NamespacePaths,
    identity: SpaceIdentity,
    binding: GenerationBindingId,
) -> u32 {
    with_root(keys, paths, identity, |root_keys| {
        root_keys.root_generation(binding).unwrap()
    })
}

/// The `quantile` of `samples`, which must be sorted.
fn quantile(samples: &[Duration], quantile: f64) -> Duration {
    let rank = ((samples.len() as f64 * quantile).ceil() as usize).clamp(1, samples.len());
    samples[rank - 1]
}

/// Create `count` people from `first` concurrently, each with three aliases,
/// answering each create's latency, sorted.
async fn create_people(
    handle: &ShardHandle,
    creator: &RequestCaller,
    person: u32,
    first: usize,
    count: usize,
) -> Vec<Duration> {
    let tasks: Vec<_> = (first..first + count)
        .map(|n| {
            let (handle, creator) = (handle.clone(), creator.clone());
            tokio::spawn(async move {
                let started = Instant::now();
                created_person(
                    &handle,
                    &creator,
                    person,
                    format!("Person {n:05}"),
                    vec![
                        format!("P{n:05} Alpha"),
                        format!("P{n:05} Beta"),
                        format!("P{n:05} Gamma"),
                    ],
                )
                .await;
                started.elapsed()
            })
        })
        .collect();
    let mut latencies = Vec::with_capacity(count);
    for task in tasks {
        latencies.push(task.await.unwrap());
    }
    latencies.sort_unstable();
    latencies
}

/// Measures one rotation of a space holding 5,000 people named by 20,000
/// mentions over a real shard and WAL: the rotation's total time, its lane
/// and keystore holds, and the latency of writes queued behind it against
/// the same writes on an idle lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "a measurement: run alone with --ignored --nocapture"]
async fn measure_a_rotation_of_five_thousand_entities() {
    const PEOPLE: usize = 5_000;
    const BATCH: usize = 50;
    const QUEUED: usize = 200;
    let fixture = Fixture::new();
    let creator = fixture.caller(fixture.first, Some(SUBJECT));
    let mut schema_admin = fixture.first_party_caller(fixture.first);
    schema_admin.permissions |= brain_metadata::api_keys::bits::SCHEMA_UPLOAD;
    let Fixture {
        _root: dir,
        stores,
        keys,
        namespace,
        first,
        ..
    } = fixture;
    drop(stores);
    let (handle, joiner) = spawn(dir.path(), &keys);
    let person = declare_person(&handle, &schema_admin, &creator).await;

    let seeding = Instant::now();
    for batch in (0..PEOPLE).step_by(BATCH) {
        create_people(&handle, &creator, person, batch, BATCH).await;
    }
    let seeded = seeding.elapsed();
    let idle = create_people(&handle, &creator, person, PEOPLE, QUEUED).await;

    let started = Instant::now();
    let rotation = tokio::spawn({
        let handle = handle.clone();
        async move {
            let rotation = handle
                .rotate_space_key(namespace, first.space(), rotation_deadline())
                .await
                .unwrap();
            (rotation, started.elapsed())
        }
    });
    tokio::time::sleep(Duration::from_millis(1)).await;
    let queued = create_people(&handle, &creator, person, PEOPLE + QUEUED, QUEUED).await;
    let (rotation, total) = rotation.await.unwrap();
    let RotationApplied::Rotated { rotated, tags } = rotation.applied() else {
        panic!("the space's key rotates: {rotation:?}");
    };
    println!(
        "seeded {PEOPLE} people / {} mentions in {:.0} ms",
        PEOPLE * 4,
        seeded.as_secs_f64() * 1e3
    );
    println!(
        "rotation: entities_rekeyed={} data_keys_rewrapped={} total_ms={:.1} \
         lane_hold_ms={:.1} custody_hold_ms={:.2}",
        tags.rewritten,
        rotated.data_keys_rewrapped,
        total.as_secs_f64() * 1e3,
        rotation.lane_hold().as_secs_f64() * 1e3,
        rotation.custody_hold().as_secs_f64() * 1e3,
    );
    for (label, latencies) in [("idle lane", &idle), ("behind rotation", &queued)] {
        println!(
            "{QUEUED} writes, {label}: p50_ms={:.1} p99_ms={:.1} max_ms={:.1}",
            quantile(latencies, 0.50).as_secs_f64() * 1e3,
            quantile(latencies, 0.99).as_secs_f64() * 1e3,
            quantile(latencies, 1.0).as_secs_f64() * 1e3,
        );
    }
    assert!(tags.rewritten >= PEOPLE, "{tags:?}");
    stop(handle, joiner).await;
}
