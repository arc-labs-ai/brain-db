//! The embedding tier of ENTITY_RESOLVE in a created space, over the wire.
//!
//! Every entity a space's derivation resolves, extracted or created, is
//! queued for a vector of its canonical name. The extractor's entity phase
//! embeds the queued names and commits their vectors to the space's
//! generation. A type-hinted ENTITY_RESOLVE whose name the lexical tiers do
//! not find then embeds the candidate and lists, among the space's own
//! entity vectors of that embedding's model, the entities its calibration
//! relates (tier 3); a cosine never binds a name, so tier 3 answers
//! Ambiguous. A space with no entity vector answers NotFound without
//! embedding, and so does an index holding more vectors than one space's
//! warm index admits.
//!
//! Every server here embeds on a keyword fixture: a candidate and a name that
//! share a keyword embed to the same unit vector. Each candidate shares only
//! part of its name's spelling: too little for the lexical tiers, enough to
//! corroborate a vector hit.

#![cfg(target_os = "linux")]

use std::sync::Arc;
use std::time::Instant;

use brain_metadata::SpaceWork;
use brain_protocol::ResolutionOutcomeWire;

use brain_server::config;

mod support_compose;
mod support_derived;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use support_derived::{
    active_records, calibrate, control_store, declare_fixture_vocabulary, declare_schema,
    embed_queue_len, entity_vectors, hint_pending, open_copy, Client, Space, Subscription,
    ORTHOGONAL, POLL_DEADLINE, POLL_INTERVAL,
};
use support_harness::{start_with_real_keystore_with_dispatcher, KeywordDispatcher, Server};

const NAMESPACE: &str = "tenant_space_entity_vectors";
const OTHER_NAMESPACE: &str = "tenant_space_entity_vectors_other";
const TARGET: Space = Space::new(NAMESPACE, "space-target");
const SIBLING: Space = Space::new(NAMESPACE, "space-sibling");
/// The target's space name under another namespace.
const NAMESAKE: Space = Space::new(OTHER_NAMESPACE, "space-target");
const SUBJECT: &str = "end-user-1";
const MODEL: [u8; 16] = [0xE1; 16];
const OTHER_MODEL: [u8; 16] = [0xE2; 16];
const KEYWORDS: &[(&str, usize)] = &[("acme", 1), ("globex", 2), ("johnson", 3)];

/// Each variant shares the keyword of its name and a part of its spelling,
/// too little for the lexical tiers and enough to corroborate a vector hit.
/// No variant is a short form (a strict subset of its name's words), which
/// resolves at tier 2.
const ACME: &str = "Acme Corporation";
const ACME_VARIANT: &str = "Acme Corp Inc";
const GLOBEX: &str = "Globex Industries";
const GLOBEX_VARIANT: &str = "Globex Ind";
const JOHNSON_VARIANT: &str = "Ann Johnson";

fn keyword_dispatcher() -> Arc<KeywordDispatcher> {
    KeywordDispatcher::new(KEYWORDS, MODEL)
}

fn assert_not_found(answer: &brain_protocol::EntityResolveResponse) {
    assert_eq!(
        (answer.outcome, answer.tier, answer.resolved_entity),
        (ResolutionOutcomeWire::NotFound, 0, [0; 16]),
        "{answer:?}"
    );
}

/// Boot with the extraction fixtures answering for [`NAMESPACE`]; the
/// provider answers for as long as the returned handle lives.
async fn start_extracting(
    data_dir: &std::path::Path,
    dispatcher: Arc<KeywordDispatcher>,
) -> (Server, support_extraction_provider::Provider) {
    let provider = support_compose::composer().await;
    let server =
        support_compose::start(data_dir, NAMESPACE, &provider, dispatcher, |spawn| spawn).await;
    (server, provider)
}

/// Declare the initials-form name label in `space`, so its memories derive
/// their named people.
async fn declare_extraction(server: &Server, space: Space) {
    declare_schema(
        server,
        space,
        SUBJECT,
        &support_compose::names_schema(space.namespace),
    )
    .await;
}

fn embedded_any(dispatcher: &KeywordDispatcher, candidate: &str) -> bool {
    dispatcher
        .embedded()
        .iter()
        .any(|text| text.contains(candidate))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn entities_resolve_by_vector_only_in_their_own_space() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let (server, _provider) = start_extracting(data_dir.path(), keyword_dispatcher()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE, OTHER_NAMESPACE]).await;
    for space in [TARGET, SIBLING, NAMESAKE] {
        svc.create_space(space, SUBJECT).await;
    }
    drop(svc);
    server.stop().await;
    calibrate(
        data_dir.path(),
        &[TARGET, SIBLING, NAMESAKE],
        MODEL,
        ORTHOGONAL,
    );
    let (server, _provider) = start_extracting(data_dir.path(), keyword_dispatcher()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE, OTHER_NAMESPACE]).await;
    let mut declared = Vec::new();
    for space in [TARGET, SIBLING, NAMESAKE] {
        declared.push(declare_fixture_vocabulary(&server, space, SUBJECT).await);
    }
    declare_extraction(&server, TARGET).await;
    let (target, sibling, namesake) = (declared[0], declared[1], declared[2]);

    // Extraction names A. Johnson; ENTITY_CREATE names Acme. Both reach a
    // stored vector.
    let mut events = Subscription::open(&server, TARGET).await;
    let memory = svc
        .encode(TARGET, SUBJECT, "A. Johnson met B. Smith on 2024-03-01.")
        .await
        .memory_id;
    events.wait_for_extraction(&[memory]).await;
    drop(events);
    let (extracted, person) = svc.extracted_entity(TARGET, "A. Johnson").await;
    let acme = svc
        .create_entity(TARGET, SUBJECT, target.organization, ACME)
        .await;
    let johnson = svc
        .wait_listed_by_vector(TARGET, JOHNSON_VARIANT, person)
        .await;
    assert_eq!(
        johnson.candidate_ids,
        vec![extracted],
        "the extracted entity is listed by its vector"
    );
    let by_vector = svc
        .wait_listed_by_vector(TARGET, ACME_VARIANT, target.organization)
        .await;
    assert_eq!(by_vector.candidate_ids, vec![acme]);
    assert_not_found(&svc.resolve(TARGET, ACME_VARIANT, target.person).await);

    // The sibling resolves its own vectors and none of the target's.
    let globex = svc
        .create_entity(SIBLING, SUBJECT, sibling.organization, GLOBEX)
        .await;
    let sibling_hit = svc
        .wait_listed_by_vector(SIBLING, GLOBEX_VARIANT, sibling.organization)
        .await;
    assert_eq!(sibling_hit.candidate_ids, vec![globex]);
    assert_not_found(
        &svc.resolve(SIBLING, ACME_VARIANT, sibling.organization)
            .await,
    );
    assert_not_found(&svc.resolve(SIBLING, JOHNSON_VARIANT, person).await);
    assert_not_found(
        &svc.resolve(TARGET, GLOBEX_VARIANT, target.organization)
            .await,
    );

    // Another namespace's space of the same name holds its own Acme.
    let namesake_acme = svc
        .create_entity(NAMESAKE, SUBJECT, namesake.organization, ACME)
        .await;
    let namesake_hit = svc
        .wait_listed_by_vector(NAMESAKE, ACME_VARIANT, namesake.organization)
        .await;
    assert_eq!(namesake_hit.candidate_ids, vec![namesake_acme]);
    assert_ne!(namesake_acme, acme);
    assert_eq!(
        svc.resolve(TARGET, ACME_VARIANT, target.organization)
            .await
            .candidate_ids,
        vec![acme],
        "the target still lists its own Acme"
    );
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_models_vectors_answer_not_found() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let dispatcher = keyword_dispatcher();
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher.clone()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    drop(svc);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher.clone()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    let organization = declare_fixture_vocabulary(&server, TARGET, SUBJECT)
        .await
        .organization;
    let acme = svc.create_entity(TARGET, SUBJECT, organization, ACME).await;
    svc.wait_listed_by_vector(TARGET, ACME_VARIANT, organization)
        .await;

    dispatcher.set_fingerprint(OTHER_MODEL);
    let other_model = svc.resolve(TARGET, ACME_VARIANT, organization).await;
    assert_not_found(&other_model);
    assert!(
        embedded_any(&dispatcher, ACME_VARIANT),
        "the candidate was embedded"
    );

    dispatcher.set_fingerprint(MODEL);
    let same_model = svc.resolve(TARGET, ACME_VARIANT, organization).await;
    assert_eq!(
        (
            same_model.outcome,
            same_model.tier,
            same_model.candidate_ids
        ),
        (ResolutionOutcomeWire::Ambiguous, 3, vec![acme])
    );
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_space_without_entity_vectors_answers_not_found_without_embedding() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let dispatcher = keyword_dispatcher();
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher.clone()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    svc.create_space(SIBLING, SUBJECT).await;
    drop(svc);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), dispatcher.clone()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    let target = declare_fixture_vocabulary(&server, TARGET, SUBJECT).await;
    let sibling = declare_fixture_vocabulary(&server, SIBLING, SUBJECT).await;

    // The target holds an entity whose vector cannot be made; the sibling
    // holds no entity at all.
    dispatcher.set_failing(true);
    let acme = svc
        .create_entity(TARGET, SUBJECT, target.organization, ACME)
        .await;
    for (space, types) in [(TARGET, target), (SIBLING, sibling)] {
        assert_not_found(&svc.resolve(space, ACME_VARIANT, types.organization).await);
    }
    assert!(
        !embedded_any(&dispatcher, ACME_VARIANT),
        "a space with no entity vector never embeds a candidate"
    );

    // A transient failure leaves the entity queued; it gains its vector once
    // the embedder answers.
    dispatcher.set_failing(false);
    let listed = svc
        .wait_listed_by_vector(TARGET, ACME_VARIANT, target.organization)
        .await;
    assert_eq!(listed.candidate_ids, vec![acme]);
    drop(svc);
    server.stop().await;
}

/// Connections that create filler entities at once.
const FILLER_WRITERS: usize = 4;

/// ENTITY_CREATE of one person named `Filler <n>` in [`TARGET`] for each `n`
/// of `numbers`, spread over [`FILLER_WRITERS`] concurrent connections.
async fn create_fillers(server: &Server, person: u32, numbers: std::ops::Range<usize>) {
    let mut writers = tokio::task::JoinSet::new();
    for writer in 0..FILLER_WRITERS {
        let mut svc = Client::connect(server, &[NAMESPACE]).await;
        let names: Vec<String> = numbers
            .clone()
            .skip(writer)
            .step_by(FILLER_WRITERS)
            .map(|n| format!("Filler {n:05}"))
            .collect();
        writers.spawn(async move {
            for name in names {
                svc.create_entity(TARGET, SUBJECT, person, &name).await;
            }
        });
    }
    while let Some(written) = writers.join_next().await {
        written.expect("filler writer finished");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_index_over_capacity_answers_not_found() {
    support_harness::install_multi_namespace_bounds();
    let capacity = brain_core::bounds::space_registry_bounds(brain_core::bounds::active(), 1)
        .slot_store()
        .warm_vector_rows()
        .get();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), keyword_dispatcher()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    drop(svc);
    server.stop().await;
    calibrate(data_dir.path(), &[TARGET], MODEL, ORTHOGONAL);
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), keyword_dispatcher()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    let types = declare_fixture_vocabulary(&server, TARGET, SUBJECT).await;

    // A full index still answers: Acme is the last of `capacity` vectors.
    create_fillers(&server, types.person, 1..capacity).await;
    let acme = svc
        .create_entity(TARGET, SUBJECT, types.organization, ACME)
        .await;
    let full = svc
        .wait_listed_by_vector(TARGET, ACME_VARIANT, types.organization)
        .await;
    assert_eq!(full.candidate_ids, vec![acme]);

    // One vector more and the index no longer answers.
    svc.create_entity(TARGET, SUBJECT, types.person, "Filler overflow")
        .await;
    let started = Instant::now();
    loop {
        let answer = svc.resolve(TARGET, ACME_VARIANT, types.organization).await;
        if answer.outcome == ResolutionOutcomeWire::NotFound {
            assert_not_found(&answer);
            break;
        }
        assert_eq!(answer.candidate_ids, vec![acme], "{answer:?}");
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "an index past capacity kept answering"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    drop(svc);
    server.stop().await;

    let records = active_records(data_dir.path(), TARGET, None).1;
    {
        let db = brain_metadata::MetadataDb::open(&records).expect("open target records");
        assert_eq!(entity_vectors(&db), capacity as u64 + 1);
        assert_eq!(embed_queue_len(&db), 0);
    }

    // A restart warms the index from disk and finds it over capacity too.
    let server =
        start_with_real_keystore_with_dispatcher(data_dir.path(), keyword_dispatcher()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    assert_not_found(&svc.resolve(TARGET, ACME_VARIANT, types.organization).await);
    drop(svc);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entity_that_loses_its_name_settles_and_its_hint_clears() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    let scratch = tempfile::tempdir().expect("scratch for store copies");
    let dispatcher = keyword_dispatcher();
    let (server, _provider) = start_extracting(data_dir.path(), dispatcher.clone()).await;
    let mut svc = Client::connect(&server, &[NAMESPACE]).await;
    svc.create_space(TARGET, SUBJECT).await;
    declare_extraction(&server, TARGET).await;
    let records = active_records(data_dir.path(), TARGET, Some(scratch.path())).1;
    let control = control_store(data_dir.path(), NAMESPACE, Some(scratch.path()));

    // The names a memory's extraction finds cannot be embedded, so they wait
    // under the space's hint.
    dispatcher.fail_texts(&["Q. Ghost", "R. Phantom"]);
    let mut events = Subscription::open(&server, TARGET).await;
    let memory = svc
        .encode(TARGET, SUBJECT, "Q. Ghost met R. Phantom.")
        .await
        .memory_id;
    events.wait_for_extraction(&[memory]).await;
    drop(events);
    svc.extracted_entity(TARGET, "Q. Ghost").await;
    svc.extracted_entity(TARGET, "R. Phantom").await;
    let marked = open_copy(&control, scratch.path()).expect("the control store opens");
    assert!(hint_pending(&marked, TARGET, SpaceWork::EntityVectors));

    // Forgetting the only memory that names them leaves them no readable
    // name; they settle without a vector once the embedder answers again.
    svc.forget(TARGET, SUBJECT, memory).await;
    dispatcher.set_failing(false);
    let started = Instant::now();
    loop {
        let queue_empty =
            open_copy(&records, scratch.path()).is_some_and(|db| embed_queue_len(&db) == 0);
        let cleared = open_copy(&control, scratch.path())
            .is_some_and(|db| !hint_pending(&db, TARGET, SpaceWork::EntityVectors));
        if queue_empty && cleared {
            break;
        }
        assert!(
            started.elapsed() < POLL_DEADLINE,
            "the unnamed entities never settled (queue empty: {queue_empty}, hint cleared: {cleared})"
        );
        tokio::time::sleep(POLL_INTERVAL).await;
    }
    drop(svc);
    server.stop().await;

    let db = brain_metadata::MetadataDb::open(&records).expect("open target records");
    assert_eq!(embed_queue_len(&db), 0);
    assert_eq!(
        entity_vectors(&db),
        0,
        "an entity with no name stores no vector"
    );
    let control = brain_metadata::MetadataDb::open(&control).expect("open control store");
    assert!(!hint_pending(&control, TARGET, SpaceWork::EntityVectors));
}
