#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_metadata::{read_events, read_status, MetadataDb, WriteEvent};
use brain_protocol::error::MemoryLifecycleReason;
use brain_protocol::{
    ErrorCodeWire, ErrorResponse, ForgetMode, ForgetRequest, ForgetResponse, MemoryGetRequest,
    MemoryInspectRequest, MemoryLifecycleWire, Opcode, RequestBody, ResponseBody, RestoreOutcome,
    RestoreRequest,
};
use brain_server::config;
use std::path::Path;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space};

const SUBJECT: &str = "owner";

fn restore(space: Space, subject: &str, memory_id: u128) -> RestoreRequest {
    RestoreRequest {
        memory_id,
        act_as: space.act_as(subject),
    }
}

async fn restore_error(
    client: &mut Client,
    request: RestoreRequest,
    expected: ErrorCodeWire,
) -> ErrorResponse {
    let (opcode, body) = client.call(RequestBody::Restore(request)).await;
    let ResponseBody::Error(error) = body else {
        panic!("expected RESTORE refusal, got {body:?}");
    };
    assert_eq!(opcode, Opcode::Error.as_u16());
    assert_eq!(error.code, expected, "{error:?}");
    error
}

async fn assert_restored(client: &mut Client, request: RestoreRequest, expected: RestoreOutcome) {
    let memory_id = request.memory_id;
    let (opcode, body) = client.call(RequestBody::Restore(request)).await;
    let ResponseBody::Restore(answer) = body else {
        panic!("expected RESTORE response, got {body:?}");
    };
    assert_eq!(opcode, Opcode::RestoreResp.as_u16());
    assert_eq!(answer.memory_id, memory_id);
    assert_eq!(answer.outcome, expected);
}

async fn assert_lifecycle_refusal(
    client: &mut Client,
    request: RestoreRequest,
    expected: MemoryLifecycleReason,
) {
    let error = restore_error(client, request, ErrorCodeWire::TransactionConflict).await;
    assert_eq!(error.details.unwrap().lifecycle_reason, Some(expected));
}

async fn forget(
    client: &mut Client,
    space: Space,
    memory_id: u128,
    mode: ForgetMode,
) -> ForgetResponse {
    let (opcode, body) = client
        .call(RequestBody::Forget(ForgetRequest {
            memory_id,
            mode,
            txn_id: None,
            act_as: space.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::Forget(forgotten) = body else {
        panic!("expected FORGET response, got {body:?}");
    };
    assert_eq!(opcode, Opcode::ForgetResp.as_u16());
    assert_eq!(forgotten.memory_id, memory_id);
    forgotten
}

/// A stopped space's committed journal: its tail position and every retained event.
fn journal(data_dir: &Path, space: Space) -> (u64, Vec<WriteEvent>) {
    let (_, records) = support_derived::active_records(data_dir, space, None);
    let db = MetadataDb::open(records).expect("open stopped space records");
    let txn = db.read_txn().expect("read committed journal");
    let tail = read_status(&txn).expect("journal status").event_tail();
    let mut position = 0;
    let mut journaled = Vec::new();
    while position < tail {
        let (missed, events) = read_events(&txn, position, 64)
            .expect("read journal page")
            .into_parts();
        assert!(missed.is_none(), "fixture journal must retain every event");
        assert!(!events.is_empty(), "journal page must advance to its tail");
        for item in events {
            position = item.position();
            journaled.push(item.event());
        }
    }
    (tail, journaled)
}

fn restored_events(data_dir: &Path, space: Space) -> Vec<u128> {
    journal(data_dir, space)
        .1
        .into_iter()
        .filter_map(|event| match event {
            WriteEvent::Restored { memory_id, .. } => Some(u128::from_be_bytes(memory_id)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn memories_restore_requires_grant_and_original_subject_in_exact_space() {
    let data = tempfile::tempdir().unwrap();
    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let home = Space::new("tenant_restore", "home");
    let sibling = Space::new(home.namespace, "sibling");
    let mut client = Client::connect(&server, &[home.namespace]).await;
    client.create_space(home, SUBJECT).await;
    client.create_space(sibling, SUBJECT).await;

    let text = "The workshop opens on Saturday.";
    let memory_id = client.encode(home, SUBJECT, text).await.memory_id;
    let mut neighbors = Vec::new();
    for index in 0..8 {
        let text = format!("Sibling inventory item {index} is in storage.");
        neighbors.push(client.encode(sibling, SUBJECT, &text).await.memory_id);
    }
    let forgotten = forget(&mut client, home, memory_id, ForgetMode::Soft).await;
    assert!(!forgotten.was_already_forgotten);
    let restore_until = forgotten.restore_until.expect("soft forget deadline");
    assert!(restore_until > 0);
    drop(client);
    server.stop().await;

    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[home.namespace]).await;
    let replayed = forget(&mut client, home, memory_id, ForgetMode::Soft).await;
    assert!(replayed.was_already_forgotten);
    assert_eq!(replayed.restore_until, Some(restore_until));

    let request = restore(home, SUBJECT, memory_id);
    let mut read_only = request.clone();
    read_only.act_as.as_mut().unwrap().grant = bits::RECALL;
    restore_error(&mut client, read_only, ErrorCodeWire::PermissionDenied).await;
    restore_error(
        &mut client,
        restore(home, "other", memory_id),
        ErrorCodeWire::PermissionDenied,
    )
    .await;
    let missing_subject = restore_error(
        &mut client,
        restore(home, "", memory_id),
        ErrorCodeWire::InvalidArgument,
    )
    .await;
    assert_eq!(
        missing_subject.details.unwrap().field.as_deref(),
        Some("subject")
    );

    restore_error(
        &mut client,
        restore(sibling, SUBJECT, memory_id),
        ErrorCodeWire::MemoryNotFound,
    )
    .await;

    assert_restored(&mut client, request.clone(), RestoreOutcome::Restored).await;
    let repeated = client.encode(home, SUBJECT, text).await;
    assert_eq!(repeated.memory_id, memory_id);
    assert!(repeated.was_deduplicated);
    let (_, body) = client
        .call(RequestBody::MemoryInspect(MemoryInspectRequest {
            memory_id,
            section_limit: None,
            as_of: None,
            include: Vec::new(),
            act_as: home.act_as(SUBJECT),
            trace: false,
            limit: None,
            cursors: None,
        }))
        .await;
    let ResponseBody::MemoryInspect(inspected) = body else {
        panic!("expected restored memory to be readable, got {body:?}");
    };
    assert_eq!(inspected.memory_id, memory_id);
    assert_eq!(inspected.text, text);
    assert_restored(&mut client, request.clone(), RestoreOutcome::AlreadyActive).await;
    drop(client);
    server.stop().await;
    assert_eq!(restored_events(data.path(), home), vec![memory_id]);

    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[home.namespace]).await;
    let (opcode, body) = client
        .call(RequestBody::MemoryGet(MemoryGetRequest {
            memory_id,
            act_as: home.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::MemoryGet(detail) = body else {
        panic!("expected restored memory detail after restart, got {body:?}");
    };
    assert_eq!(opcode, Opcode::MemoryGetResp.as_u16());
    assert_eq!(detail.memory.memory_id, memory_id);
    assert_eq!(detail.memory.space_id, home.id());
    assert_eq!(detail.memory.text, text);
    assert_eq!(detail.memory.lifecycle, MemoryLifecycleWire::Current);
    let repeated = client.encode(home, SUBJECT, text).await;
    assert_eq!(repeated.memory_id, memory_id);
    assert!(repeated.was_deduplicated);
    assert_restored(&mut client, request.clone(), RestoreOutcome::AlreadyActive).await;

    let forgotten = forget(&mut client, home, memory_id, ForgetMode::Hard).await;
    assert!(!forgotten.was_already_forgotten);
    assert_eq!(forgotten.restore_until, None);
    drop(client);
    server.stop().await;
    let (erased_tail, erased_journal) = journal(data.path(), home);
    assert!(
        erased_journal.iter().all(|event| !matches!(
            event,
            WriteEvent::Restored { memory_id: named, .. } if u128::from_be_bytes(*named) == memory_id
        )),
        "a hard forget leaves no Restored notice naming the erased memory: {erased_journal:?}"
    );

    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let mut client = Client::connect(&server, &[home.namespace]).await;
    for _ in 0..2 {
        assert_lifecycle_refusal(
            &mut client,
            request.clone(),
            MemoryLifecycleReason::HardForgotten,
        )
        .await;
    }
    for neighbor in neighbors {
        assert_restored(
            &mut client,
            restore(sibling, SUBJECT, neighbor),
            RestoreOutcome::AlreadyActive,
        )
        .await;
    }
    drop(client);
    server.stop().await;
    assert_eq!(journal(data.path(), home), (erased_tail, erased_journal));
    assert!(restored_events(data.path(), sibling).is_empty());
}

#[tokio::test]
async fn memories_restore_refuses_closed_window_over_native_wire() {
    let data = tempfile::tempdir().unwrap();
    let server = support_harness::start_with_real_keystore_from_config(
        data.path(),
        support_harness::stub_dispatcher(),
        |config| config.memory = toml::from_str("forget_grace = 0").unwrap(),
    )
    .await;
    let space = Space::new("tenant_restore_expired", "home");
    let mut client = Client::connect(&server, &[space.namespace]).await;
    client.create_space(space, SUBJECT).await;
    let id = client
        .encode(space, SUBJECT, "The contract has reached its expiry date.")
        .await
        .memory_id;
    client.forget(space, SUBJECT, id).await;

    // A zero grace window closes at the committed tombstone timestamp.
    // The owner clock test pins the exact equality with an injected clock.
    for _ in 0..2 {
        assert_lifecycle_refusal(
            &mut client,
            restore(space, SUBJECT, id),
            MemoryLifecycleReason::RestoreWindowClosed,
        )
        .await;
    }
    drop(client);
    server.stop().await;
    assert!(restored_events(data.path(), space).is_empty());
}
