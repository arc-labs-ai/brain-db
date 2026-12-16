#![cfg(target_os = "linux")]

mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_metadata::tables::memory_artifacts::ArtifactQuestionSource;
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::{
    EncodeRequest, ErrorCodeWire, ForgetMode, ForgetRequest, MatchedQuestion,
    MatchedQuestionSourceWire, RequestBody, ResponseBody, RestoreRequest,
};
use brain_server::config;
use support_derived::{Client, Space};

const SPACE: Space = Space::new("test", "question-lifecycle");
const SUBJECT: &str = "reader";
const QUESTION: &str = "Who catalogued the cedar archive?";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memories_forget_and_restore_question_points() {
    let data = tempfile::tempdir().expect("isolated storage");
    let embed = support_harness::KeywordDispatcher::new(&[("cedar", 0), ("pond", 1)], [0x34; 16]);
    let start = || {
        support_harness::start_with_real_keystore_with_dispatcher_drain_disabled(
            data.path(),
            embed.clone(),
        )
    };
    let server = start().await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut ids = Vec::new();
    for text in
        std::iter::once("cedar catalog".to_owned()).chain((0..11).map(|n| format!("pond note {n}")))
    {
        let (_, response) = client
            .call(RequestBody::Encode(EncodeRequest {
                source_context: Some(support_harness::creator_context("archivist", &text)),
                text,
                session_id: 0,
                txn_id: None,
                act_as: SPACE.act_as(SUBJECT),
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: true,
            }))
            .await;
        let ResponseBody::Encode(encoded) = response else {
            panic!("ENCODE: {response:?}");
        };
        ids.push(encoded.memory_id);
    }
    assert_eq!(
        ids.iter().collect::<std::collections::HashSet<_>>().len(),
        12
    );
    let memory_id = ids[0];

    let request = brain_protocol::RecallRequest {
        act_as: SPACE.act_as(SUBJECT),
        confidence_threshold: 0.75,
        ..support_exchange::request(QUESTION, 12)
    };
    let baseline = support_exchange::recall(&mut client, request.clone()).await;
    assert_eq!(baseline.len(), 1);
    assert_eq!(baseline[0].memory_id, memory_id);
    assert_eq!(baseline[0].matched_question, None);
    drop(client);
    server.stop().await;
    seed_recall_questions(
        data.path(),
        MemoryId::from_raw(memory_id),
        &embed.vector_of("cedar"),
    );

    let server = start().await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    let restore = || {
        RequestBody::Restore(RestoreRequest {
            memory_id,
            act_as: SPACE.act_as(SUBJECT),
        })
    };
    let expected = MatchedQuestion {
        ordinal: 1,
        source: MatchedQuestionSourceWire::Hyde,
        text: QUESTION.into(),
    };
    for mode in [ForgetMode::Soft, ForgetMode::Hard] {
        let hits = support_exchange::recall(&mut client, request.clone()).await;
        assert_eq!(hits.len(), 1, "recall before {mode:?} forget");
        assert_eq!(hits[0].memory_id, memory_id);
        assert_eq!(hits[0].matched_question.as_ref(), Some(&expected));

        let (_, response) = client
            .call(RequestBody::Forget(ForgetRequest {
                memory_id,
                mode,
                txn_id: None,
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        assert!(
            matches!(response, ResponseBody::Forget(_)),
            "FORGET: {response:?}"
        );
        assert!(support_exchange::recall(&mut client, request.clone())
            .await
            .is_empty());

        let (_, response) = client.call(restore()).await;
        match mode {
            ForgetMode::Soft => assert!(
                matches!(response, ResponseBody::Restore(_)),
                "RESTORE: {response:?}"
            ),
            ForgetMode::Hard => {
                let ResponseBody::Error(error) = response else {
                    panic!("hard-forgotten RESTORE: {response:?}");
                };
                assert_eq!(error.code, ErrorCodeWire::TransactionConflict);
                assert_eq!(
                    error.details.expect("lifecycle details").lifecycle_reason,
                    Some(MemoryLifecycleReason::HardForgotten)
                );
                assert!(support_exchange::recall(&mut client, request.clone())
                    .await
                    .is_empty());
            }
        }
    }
    drop(client);
    server.stop().await;
}

fn seed_recall_questions(path: &std::path::Path, id: MemoryId, vector: &[f32; VECTOR_DIM]) {
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::memory_artifacts::ArtifactQuestion;
    use brain_metadata::tables::memory_payload::{put_artifact_questions, MemoryKeying};
    use brain_metadata::{AidsCache, GenerationKeyState, GenerationRootKeys, MetadataDb, RowScope};
    use brain_storage::wal::Lsn;
    use redb::ReadableTable;

    let namespace = support_derived::namespace_paths(path, SPACE.namespace, None);
    let (identity, records) = support_derived::active_records(path, SPACE, None);
    let config = config::KeystoreConfig {
        dir: Some(path.join("keystore")),
        replica_dir: Some(path.join("destruction-log")),
        signing_seed: None,
    };
    let sources = brain_server::shard::keys::open(&config, path, None).unwrap();
    let (_, mut custody, ring) = sources
        .open_generation_custody_existing(&namespace)
        .unwrap()
        .into_parts();
    let root = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let GenerationKeyState::Live(snapshot) = root.lookup_existing().unwrap() else {
        panic!("fixture generation must have live keys");
    };

    let db = MetadataDb::open(records).unwrap();
    let write = db.write_txn().unwrap();
    let row = write
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let scope = RowScope::new(id.namespace(), identity.space());
    let keying = MemoryKeying::of_row(scope, &row).unwrap();
    let keys = root
        .replay_payload_key(snapshot.binding(), row.subject())
        .unwrap();
    put_artifact_questions(
        &write,
        Some(&keys),
        &keying,
        Lsn(2),
        vec![ArtifactQuestion {
            ordinal: 1,
            source: ArtifactQuestionSource::Hyde,
            text: QUESTION.into(),
            answer: None,
        }],
    )
    .unwrap();
    write.commit().unwrap();

    let aids = AidsCache::open(namespace.aids_cache()).unwrap();
    let write = aids.write_txn().unwrap();
    brain_metadata::hype_vector_put(&write, id, 2, 1, vector).unwrap();
    write.commit().unwrap();
}
