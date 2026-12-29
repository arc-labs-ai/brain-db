//! `/v1/backfill` (resumable worker) — end-to-end integration.
//!
//! Distinct from `tests/extract_backfill.rs`, which drives the one-shot
//! `POST /v1/extract/backfill` re-enqueue. This suite drives the
//! resumable, checkpointed `BackfillWorker` through its HTTP admin
//! surface: `POST` submits a run and returns its id + per-shard
//! progress, `GET` snapshots progress, and `DELETE /v1/backfill/<id>`
//! flags the run for cancellation. It verifies the admin route reaches
//! the per-shard worker handle (through the shard message loop) and
//! renders well-formed JSON — the wire opcodes reject as HTTP-only.

#![cfg(target_os = "linux")]

use std::io::{Read, Write};
use std::net::TcpStream as StdTcpStream;
use std::time::Duration;

use brain_server::config;

mod support_derived;
mod support_harness;

use support_harness::start_in;
use tempfile::TempDir;

/// Overall budget for an admin response.
const HTTP_READ_DEADLINE: Duration = Duration::from_secs(60);

/// Blocking HTTP request (no body) that runs inside `spawn_blocking`.
/// Returns `(status_code, body_string)`.
fn http_request(admin_addr: &str, method: &str, path: &str) -> (u16, String) {
    let mut stream = StdTcpStream::connect_timeout(
        &admin_addr.parse().expect("admin addr"),
        Duration::from_secs(5),
    )
    .expect("connect admin");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    // Admin /v1 routes are gated on the operator secret; Config::for_tests
    // sets it to "test-admin-token".
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {admin_addr}\r\nContent-Length: 0\r\n\
         Authorization: Bearer test-admin-token\r\n\
         Connection: close\r\nAccept: */*\r\n\r\n",
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    let deadline = std::time::Instant::now() + HTTP_READ_DEADLINE;
    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                assert!(
                    std::time::Instant::now() < deadline,
                    "admin {method} {path} produced no response within {HTTP_READ_DEADLINE:?} \
                     ({} bytes buffered)",
                    raw.len(),
                );
            }
            Err(e) => panic!(
                "admin {method} {path} read failed after {} bytes: {e}",
                raw.len()
            ),
        }
    }
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| {
            panic!(
                "admin {method} {path} response has no header/body delimiter ({} bytes): {:?}",
                raw.len(),
                String::from_utf8_lossy(&raw[..raw.len().min(256)]),
            )
        });
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body = String::from_utf8_lossy(&raw[split + 4..]).to_string();
    (status, body)
}

/// Pull the `backfill_id` hex out of a submit response body.
fn extract_backfill_id(body: &str) -> String {
    let key = "\"backfill_id\":\"";
    let start = body.find(key).expect("backfill_id in body") + key.len();
    let rest = &body[start..];
    let end = rest.find('"').expect("closing quote");
    rest[..end].to_owned()
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// Submit a run via `POST`, read progress via `GET`, then `DELETE` the
/// run id. Each step must reach the per-shard worker and return
/// well-formed JSON — proving the HTTP surface (not the wire) drives the
/// resumable worker.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submit_status_cancel_round_trip() {
    let data_dir = TempDir::new().expect("tmp");
    let server = start_in(data_dir.path(), 1).await;
    let admin_addr = server.admin_addr.to_string();

    // ── POST submit ────────────────────────────────────────────────────
    let addr = admin_addr.clone();
    let (status, body) = tokio::task::spawn_blocking(move || {
        http_request(&addr, "POST", "/v1/backfill?all&extractors=1")
    })
    .await
    .expect("join");
    assert_eq!(status, 200, "submit body: {body}");
    assert!(body.contains("\"backfill_id\":\""), "submit body: {body}");
    assert!(body.contains("\"shards\":1"), "submit body: {body}");
    assert!(body.contains("\"progress\":["), "submit body: {body}");
    let id = extract_backfill_id(&body);
    assert_eq!(id.len(), 32, "expected 32-char simple uuid, got {id:?}");

    // ── GET status ─────────────────────────────────────────────────────
    let addr = admin_addr.clone();
    let (status, body) =
        tokio::task::spawn_blocking(move || http_request(&addr, "GET", "/v1/backfill"))
            .await
            .expect("join");
    assert_eq!(status, 200, "status body: {body}");
    assert!(body.contains("\"progress\":["), "status body: {body}");
    assert!(body.contains("\"shard\":0"), "status body: {body}");

    // ── DELETE cancel ──────────────────────────────────────────────────
    let addr = admin_addr.clone();
    let path = format!("/v1/backfill/{id}");
    let (status, body) = tokio::task::spawn_blocking(move || http_request(&addr, "DELETE", &path))
        .await
        .expect("join");
    assert_eq!(status, 200, "cancel body: {body}");
    assert!(body.contains("\"cancelled\":["), "cancel body: {body}");
    assert!(body.contains("\"any_cancelled\":"), "cancel body: {body}");
    assert!(body.contains(&id), "cancel echoes run id: {body}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn memories_operator_backfill_two_extractors() {
    use brain_core::MemoryId;
    use brain_metadata::tables::extractor_audit::{
        pipeline_audit_entry, pipeline_status, record_extracted, ExtractorItemCounts,
        ExtractorPipelineAuditEntry,
    };
    use brain_metadata::tables::worker_checkpoints::{self, CheckpointSubject};
    use brain_metadata::{extraction_queue_drain, extraction_queue_remove, MetadataDb};
    use brain_workers::workers::backfill::WORKER_ID;
    use support_derived::{active_records, Client, Space};
    use support_harness::start_with_real_keystore_drain_disabled;
    use tracing::Span;

    const SPACE: Space = Space::new("test", "operator-backfill");
    const SUBJECT: &str = "operator-backfill-owner";
    const EXTRACTORS: [u32; 2] = [1, 2];
    const POLL_BUDGET: Duration = Duration::from_secs(30);

    let data_dir = TempDir::new().expect("fixture data");
    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let mut client = Client::connect(&server, &[SPACE.namespace]).await;
    client.create_space(SPACE, SUBJECT).await;
    let mut fixture_ids = Vec::new();
    for slot in 0..10 {
        let encoded = client
            .encode(SPACE, SUBJECT, &format!("operator backfill memory {slot}"))
            .await;
        fixture_ids.push(MemoryId::from_raw(encoded.memory_id));
    }
    drop(client);
    server.stop().await;

    let (_, records) = active_records(data_dir.path(), SPACE, None);
    let memory = fixture_ids[0];
    let original_audit_time = 1;
    {
        let db = MetadataDb::open(&records).expect("open stopped fixture");
        let txn = db
            .write_txn()
            .expect("prepare completed extraction fixture");
        for id in fixture_ids {
            extraction_queue_remove(&txn, id).expect("clear fixture queue row");
        }
        record_extracted(
            &txn,
            &ExtractorPipelineAuditEntry::new(
                memory,
                original_audit_time,
                pipeline_status::SUCCESS,
                String::new(),
                0,
                0,
                0,
                ExtractorItemCounts::zero(),
                0,
            ),
        )
        .expect("record successful extraction");
        txn.commit().expect("commit completed extraction fixture");
    }

    let server = start_with_real_keystore_drain_disabled(data_dir.path()).await;
    let admin_addr = server.admin_addr.to_string();
    let address = admin_addr.clone();
    let path = format!(
        "/v1/backfill?start={id}&end={id}&extractors={first},{second}",
        id = memory.raw(),
        first = EXTRACTORS[0],
        second = EXTRACTORS[1],
    );
    let span = Span::current();
    let (status, body) = tokio::task::spawn_blocking(move || {
        span.in_scope(|| http_request(&address, "POST", &path))
    })
    .await
    .expect("join backfill submission");
    assert_eq!(status, 200, "submit body: {body}");
    let id = extract_backfill_id(&body);
    assert_eq!(id.len(), 32, "submit body: {body}");

    let deadline = tokio::time::Instant::now() + POLL_BUDGET;
    let mut pending_cause = format!("no status response for accepted backfill {id}");
    let progress = loop {
        let address = admin_addr.clone();
        let span = Span::current();
        let poll = tokio::task::spawn_blocking(move || {
            span.in_scope(|| http_request(&address, "GET", "/v1/backfill"))
        });
        let (status, body) = tokio::time::timeout_at(deadline, poll)
            .await
            .unwrap_or_else(|_| panic!("backfill status deadline expired: {pending_cause}"))
            .expect("join backfill status read");
        assert_eq!(status, 200, "status body: {body}");
        let snapshot: serde_json::Value = serde_json::from_str(&body).expect("status JSON");
        assert_eq!(snapshot["shards"], 1, "status body: {body}");
        let progress = &snapshot["progress"][0];
        assert_eq!(progress["shard"], 0, "status body: {body}");
        if progress["request_id"].as_str() == Some(id.as_str()) && progress["running"] == false {
            break snapshot;
        }
        pending_cause = format!("waiting for backfill {id} to finish; last status: {body}");
        tokio::time::sleep_until(
            (tokio::time::Instant::now() + Duration::from_millis(100)).min(deadline),
        )
        .await;
        assert!(tokio::time::Instant::now() < deadline, "{pending_cause}");
    };

    server.stop().await;
    let progress = &progress["progress"][0];
    assert_eq!(progress["completed"], 2, "terminal progress: {progress}");
    assert_eq!(progress["failed"], 0, "terminal progress: {progress}");
    assert_eq!(
        progress["skipped_already_completed"], 0,
        "terminal progress: {progress}"
    );

    let db = MetadataDb::open(records).expect("reopen owner records");
    let read = db.read_txn().expect("read committed backfill effects");
    for extractor_id in EXTRACTORS {
        let subject = CheckpointSubject::MemoryExtractor {
            memory: memory.to_be_bytes(),
            extractor_id,
        };
        let row = worker_checkpoints::get(&read, WORKER_ID, &subject)
            .expect("read pair checkpoint")
            .unwrap_or_else(|| panic!("missing checkpoint for extractor {extractor_id}"));
        assert!(row.is_completed(), "extractor {extractor_id} must complete");
    }
    let queue = extraction_queue_drain(&read, 11).expect("read committed extraction queue");
    assert_eq!(queue.len(), 1, "expected one queued memory: {queue:?}");
    assert_eq!(queue[0].0, memory);
    let audit = pipeline_audit_entry(&read, memory)
        .expect("read previous extraction audit")
        .expect("backfill preserves the successful audit");
    assert_eq!(audit.status, pipeline_status::SUCCESS);
    assert_eq!(audit.extracted_at_unix_nanos, original_audit_time);
}

/// A malformed run id in the `DELETE` path is a `400`, not a `500`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancel_rejects_bad_id_400() {
    let data_dir = TempDir::new().expect("tmp");
    let server = start_in(data_dir.path(), 1).await;
    let admin_addr = server.admin_addr.to_string();

    let (status, _body) = tokio::task::spawn_blocking(move || {
        http_request(&admin_addr, "DELETE", "/v1/backfill/not-a-uuid")
    })
    .await
    .expect("join");
    assert_eq!(status, 400);
}

/// A submit with a missing / empty extractor list is a `400`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn submit_rejects_missing_extractors_400() {
    let data_dir = TempDir::new().expect("tmp");
    let server = start_in(data_dir.path(), 1).await;
    let admin_addr = server.admin_addr.to_string();

    let (status, _body) =
        tokio::task::spawn_blocking(move || http_request(&admin_addr, "POST", "/v1/backfill?all"))
            .await
            .expect("join");
    assert_eq!(status, 400);
}
