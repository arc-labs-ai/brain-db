#![cfg(target_os = "linux")]

use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::MetadataDb;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, OpsContext, RealWriterHandle, RequestCaller};
use brain_planner::{SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    EntityCreateRequest, EntityCreateResponse, EvidenceRefWire, StatementCreateRequest,
    StatementCreateResponse, StatementKindWire, StatementObjectWire, StatementValueWire,
};

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
            Ok(v)
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for text in texts {
                out.push(self.embed(text).await?);
            }
            Ok(out)
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

struct Fixture {
    ctx: OpsContext,
    metadata: SharedMetadataDb,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let metadata: SharedMetadataDb =
        Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).expect("open metadata"));
    // One resolver for the writer and the executor both.
    let stores = brain_ops::test_support::keyed_stores_for_tests(metadata.clone(), tempdir.path());
    let writer = Arc::new(RealWriterHandle::new(stores.clone()));
    let embedder: Arc<dyn Dispatcher> = Arc::new(MockDispatcher);
    let executor = brain_ops::test_support::executor_sharing_stores(
        embedder,
        stores,
        writer as Arc<dyn WriterHandle>,
    );
    let ctx = brain_ops::test_support::ops_context_for_tests(executor, tempdir.path());
    std::mem::forget(tempdir);
    Fixture { ctx, metadata }
}

const SPACE: [u8; 16] = [0xA1; 16];
/// Three world instants, all in the past relative to the record clock, so
/// the ladder's world-time rung has an ordering to read and no claim is a
/// plan.
const T0: u64 = 1_600_000_000_000_000_000;
const T1: u64 = 1_600_000_001_000_000_000;
const T2: u64 = 1_600_000_002_000_000_000;

const ZERO_ID: [u8; 16] = [0u8; 16];

fn caller() -> RequestCaller {
    RequestCaller::from_scope(
        brain_core::SpaceId(uuid::Uuid::from_bytes(SPACE)),
        [0u8; 16],
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
        "acme".to_string(),
        brain_metadata::api_keys::bits::FULL,
    )
}

fn one_hot(seed: usize) -> [f32; brain_embed::VECTOR_DIM] {
    let mut v = [0.0; brain_embed::VECTOR_DIM];
    v[seed % brain_embed::VECTOR_DIM] = 1.0;
    v
}

impl Fixture {
    fn intern_namespace(&self, name: &str) {
        let wtxn = self.metadata.write_txn().expect("write txn");
        brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 0).expect("intern");
        wtxn.commit().expect("commit");
    }

    /// The space store the caller's statements live in: the one store whose
    /// rows hold `statement_id`.
    fn space_store(&self, statement_id: brain_core::StatementId) -> SharedMetadataDb {
        self.ctx
            .executor
            .stores
            .sweep_targets()
            .into_iter()
            .find(|store| {
                let rtxn = store.read_txn().unwrap();
                brain_metadata::statement::statement_get(&rtxn, statement_id)
                    .unwrap()
                    .is_some()
            })
            .expect("the statement lives in one space store")
    }

    /// Both slots of `statement_id`, each with its own vector, stored in the
    /// space's aid cache, so every point the statement owns is independently
    /// probeable.
    fn seed_question_points(
        &self,
        statement_id: [u8; 16],
        object_vector: &[f32; brain_embed::VECTOR_DIM],
        subject_vector: &[f32; brain_embed::VECTOR_DIM],
    ) {
        let id = brain_core::StatementId::from(statement_id);
        let store = self.space_store(id);
        let aids = store.aids().expect("a space store carries its aid cache");
        let wtxn = aids.write_txn().unwrap();
        brain_metadata::statement_question_put(
            &wtxn,
            id,
            0,
            brain_core::Slot::Object,
            object_vector,
        )
        .unwrap();
        brain_metadata::statement_question_put(
            &wtxn,
            id,
            1,
            brain_core::Slot::Subject,
            subject_vector,
        )
        .unwrap();
        wtxn.commit().unwrap();
        brain_planner::executor::pools::update_if_loaded(
            &store,
            brain_planner::executor::pools::Lane::StatementQuestion,
            |pool| {
                pool.insert(
                    statement_id,
                    brain_core::Slot::Object.as_u8(),
                    object_vector,
                );
                pool.insert(
                    statement_id,
                    brain_core::Slot::Subject.as_u8(),
                    subject_vector,
                );
            },
        );
    }

    /// Statement ids a real search of every space's question-bridge pool
    /// still returns for `vector`.
    fn probeable(&self, vector: &[f32; brain_embed::VECTOR_DIM]) -> Vec<brain_core::StatementId> {
        use brain_planner::executor::pools::{owner_statement, with_pool, Lane};
        self.ctx
            .executor
            .stores
            .sweep_targets()
            .iter()
            .flat_map(|store| {
                with_pool(store, Lane::StatementQuestion, |pool| {
                    pool.search(vector, 16, 64, |_| true)
                        .into_iter()
                        .filter(|(_, _, score)| *score > 0.5)
                        .map(|(owner, _, _)| owner_statement(&owner))
                        .collect::<Vec<_>>()
                })
            })
            .collect()
    }
}

async fn create_entity(fix: &Fixture, request_id: [u8; 16], canonical: &str) -> [u8; 16] {
    let req = EntityCreateRequest {
        entity_type_id: 1,
        canonical_name: canonical.to_string(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        request_id,
        act_as: None,
    };
    match single_body(
        dispatch(RequestBody::EntityCreate(req), caller(), &fix.ctx)
            .await
            .expect("entity_create"),
    ) {
        ResponseBody::EntityCreate(EntityCreateResponse { entity_id }) => entity_id,
        other => panic!("expected EntityCreate, got {other:?}"),
    }
}

/// `valid_from` is required rather than defaulted, because the resolution
/// ladder's world-time rung reads it: two equal-tier claims from one channel
/// with the SAME `valid_from` carry no ordering and contest (§6c rung 3)
/// instead of superseding. A fixture that wants a supersession has to say
/// when each claim became true, and both instants must be at or before the
/// record instant — a later one is a plan, and a plan never retires a fact.
async fn create_statement(
    fix: &Fixture,
    request_id: [u8; 16],
    kind: StatementKindWire,
    subject: [u8; 16],
    predicate: &str,
    value: &str,
    valid_from_unix_nanos: u64,
) -> StatementCreateResponse {
    let req = StatementCreateRequest {
        kind,
        subject,
        predicate: predicate.to_string(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
        confidence: 0.95,
        evidence: EvidenceRefWire::Inline(Vec::new()),
        extractor_id: 0,
        valid_from_unix_nanos,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        request_id,
        act_as: None,
    };
    match single_body(
        dispatch(RequestBody::StatementCreate(req), caller(), &fix.ctx)
            .await
            .expect("statement_create"),
    ) {
        ResponseBody::StatementCreate(response) => response,
        other => panic!("expected StatementCreate, got {other:?}"),
    }
}

#[test]
fn auto_supersede_retires_the_superseded_statements_question_points() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.intern_namespace("acme");
        let subject = create_entity(&fix, [1; 16], "alpha").await;

        let first = create_statement(
            &fix,
            [2; 16],
            StatementKindWire::Attribute,
            subject,
            "app:city",
            "Paris",
            T0,
        )
        .await;
        assert_eq!(
            first.auto_superseded, ZERO_ID,
            "the first Attribute write must have no prior current statement to supersede"
        );
        // Seed before the superseding write because the handler retires these points during it.
        let first_object = one_hot(0);
        let first_subject = one_hot(1);
        fix.seed_question_points(first.statement_id, &first_object, &first_subject);
        assert!(
            fix.probeable(&first_object)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "a current statement must be a question-bridge probe target"
        );
        assert!(
            fix.probeable(&first_subject)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "both question-bridge slots for a current statement must be live"
        );

        let second = create_statement(
            &fix,
            [3; 16],
            StatementKindWire::Attribute,
            subject,
            "app:city",
            "Berlin",
            T1,
        )
        .await;
        assert_eq!(
            second.auto_superseded, first.statement_id,
            "an Attribute write must auto-supersede the prior current statement"
        );
        assert_ne!(
            second.statement_id, first.statement_id,
            "an auto-superseding write must create a distinct replacement statement"
        );
        assert!(
            !fix.probeable(&first_object)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "a superseded statement's object point must stop being a question-bridge probe target"
        );
        assert!(
            !fix.probeable(&first_subject)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "a superseded statement's subject point must stop being a question-bridge probe target"
        );
    })
}

#[test]
fn auto_supersede_leaves_an_unrelated_statements_question_points_alone() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.intern_namespace("acme");
        let subject_a = create_entity(&fix, [1; 16], "alpha").await;
        let subject_b = create_entity(&fix, [2; 16], "beta").await;

        let a1 = create_statement(
            &fix,
            [3; 16],
            StatementKindWire::Attribute,
            subject_a,
            "app:city",
            "Paris",
            T0,
        )
        .await;
        let b1 = create_statement(
            &fix,
            [4; 16],
            StatementKindWire::Attribute,
            subject_b,
            "app:city",
            "Lisbon",
            T0,
        )
        .await;
        let a_object = one_hot(0);
        let a_subject = one_hot(1);
        let b_object = one_hot(2);
        let b_subject = one_hot(3);
        fix.seed_question_points(a1.statement_id, &a_object, &a_subject);
        fix.seed_question_points(b1.statement_id, &b_object, &b_subject);

        let a2 = create_statement(
            &fix,
            [5; 16],
            StatementKindWire::Attribute,
            subject_a,
            "app:city",
            "Berlin",
            T1,
        )
        .await;
        assert_eq!(
            a2.auto_superseded, a1.statement_id,
            "an Attribute write must auto-supersede the prior current statement"
        );

        assert!(
            !fix.probeable(&a_object)
                .contains(&brain_core::StatementId::from(a1.statement_id)),
            "the superseded statement's object point must lose its question-bridge slot"
        );
        assert!(
            !fix.probeable(&a_subject)
                .contains(&brain_core::StatementId::from(a1.statement_id)),
            "the superseded statement's subject point must lose its question-bridge slot"
        );
        assert!(
            fix.probeable(&b_object)
                .contains(&brain_core::StatementId::from(b1.statement_id)),
            "an unrelated current statement's object point must remain probeable"
        );
        assert!(
            fix.probeable(&b_subject)
                .contains(&brain_core::StatementId::from(b1.statement_id)),
            "an unrelated current statement's subject point must remain probeable"
        );
    })
}

#[test]
fn a_cumulative_fact_write_retires_no_question_points() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.intern_namespace("acme");
        let subject = create_entity(&fix, [1; 16], "alpha").await;

        let f1 = create_statement(
            &fix,
            [2; 16],
            StatementKindWire::Fact,
            subject,
            "app:note",
            "one",
            T0,
        )
        .await;
        let object = one_hot(0);
        let subject_vector = one_hot(1);
        fix.seed_question_points(f1.statement_id, &object, &subject_vector);

        let f2 = create_statement(
            &fix,
            [3; 16],
            StatementKindWire::Fact,
            subject,
            "app:note",
            "two",
            T1,
        )
        .await;
        assert_eq!(
            f2.auto_superseded, ZERO_ID,
            "cumulative Fact writes must supersede nothing"
        );

        assert!(
            fix.probeable(&object)
                .contains(&brain_core::StatementId::from(f1.statement_id)),
            "a cumulative Fact write must preserve the prior statement's object point"
        );
        assert!(
            fix.probeable(&subject_vector)
                .contains(&brain_core::StatementId::from(f1.statement_id)),
            "a cumulative Fact write must preserve the prior statement's subject point"
        );
    })
}

#[test]
fn a_third_attribute_write_retires_the_second_statement_not_the_chain_root() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.intern_namespace("acme");
        let subject = create_entity(&fix, [1; 16], "alpha").await;

        let first = create_statement(
            &fix,
            [2; 16],
            StatementKindWire::Attribute,
            subject,
            "app:city",
            "Paris",
            T0,
        )
        .await;
        assert_eq!(
            first.auto_superseded, ZERO_ID,
            "the first Attribute write must have no prior current statement to supersede"
        );
        // Seed its points before write 2, which retires them.
        let first_object = one_hot(0);
        let first_subject = one_hot(1);
        fix.seed_question_points(first.statement_id, &first_object, &first_subject);

        let second = create_statement(
            &fix,
            [3; 16],
            StatementKindWire::Attribute,
            subject,
            "app:city",
            "Berlin",
            T1,
        )
        .await;
        assert_eq!(
            second.auto_superseded, first.statement_id,
            "the second Attribute write must supersede the first current statement"
        );
        // Seed the second statement's points before write 3, which is what must retire them.
        let second_object = one_hot(2);
        let second_subject = one_hot(3);
        fix.seed_question_points(second.statement_id, &second_object, &second_subject);

        assert!(
            fix.probeable(&second_object)
                .contains(&brain_core::StatementId::from(second.statement_id)),
            "the current second statement's object point must remain a question-bridge probe target"
        );
        assert!(
            fix.probeable(&second_subject)
                .contains(&brain_core::StatementId::from(second.statement_id)),
            "the current second statement's subject point must remain a question-bridge probe target"
        );
        assert!(
            !fix.probeable(&first_object)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "the first superseded statement's object point must not remain a question-bridge probe target"
        );
        assert!(
            !fix.probeable(&first_subject)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "the first superseded statement's subject point must not remain a question-bridge probe target"
        );

        let third = create_statement(
            &fix,
            [4; 16],
            StatementKindWire::Attribute,
            subject,
            "app:city",
            "Lisbon",
            T2,
        )
        .await;
        assert_eq!(
            third.auto_superseded, second.statement_id,
            "the third Attribute write must supersede the second current statement"
        );
        assert_ne!(
            third.statement_id, second.statement_id,
            "an auto-superseding write must create a distinct replacement statement"
        );

        assert!(
            !fix.probeable(&second_object)
                .contains(&brain_core::StatementId::from(second.statement_id)),
            "the actually superseded second statement's object point must lose its question-bridge slot"
        );
        assert!(
            !fix.probeable(&second_subject)
                .contains(&brain_core::StatementId::from(second.statement_id)),
            "the actually superseded second statement's subject point must lose its question-bridge slot"
        );
        assert!(
            !fix.probeable(&first_object)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "the first statement's object point remains retired by its own supersession"
        );
        assert!(
            !fix.probeable(&first_subject)
                .contains(&brain_core::StatementId::from(first.statement_id)),
            "each supersession must retire the statement it actually replaced, not the root of the chain"
        );
    })
}
