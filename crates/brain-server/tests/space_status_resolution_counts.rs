#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};

use brain_metadata::{MetadataDb, ResolutionEvent, SpaceSettlement};
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::ops::space_state::{SpaceStatusRequest, SpaceStatusResponse};

use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space};
use support_harness::{
    install_multi_namespace_bounds, start_with_real_keystore_drain_disabled, Server,
};

const NAMESPACE: &str = "tenant_resolution_counts";
const SPACE: Space = Space::new(NAMESPACE, "resolution");
const SUBJECT: &str = "resolution-subject";

async fn start(path: &Path) -> Server {
    install_multi_namespace_bounds();
    start_with_real_keystore_drain_disabled(path).await
}

async fn status(client: &mut Client) -> SpaceStatusResponse {
    let (opcode, body) = client
        .call(RequestBody::SpaceStatus(SpaceStatusRequest {
            act_as: SPACE.act_as(SUBJECT),
        }))
        .await;
    assert_eq!(opcode, 0x00e0, "{body:?}");
    let ResponseBody::SpaceStatus(status) = body else {
        panic!("expected SPACE_STATUS, got {body:?}");
    };
    status
}

async fn create_space(path: &Path) -> (PathBuf, SpaceStatusResponse) {
    let server = start(path).await;
    let mut client = Client::connect(&server, &[NAMESPACE]).await;
    client.create_space(SPACE, SUBJECT).await;
    let fresh = status(&mut client).await;
    drop(client);
    server.stop().await;
    (support_derived::active_records(path, SPACE, None).1, fresh)
}

fn record(records: &Path, events: &[ResolutionEvent]) {
    let db = MetadataDb::open(records).expect("open stopped space records");
    let txn = db.write_txn().expect("write space records");
    SpaceSettlement::record_resolution(&txn, events).expect("record resolution events");
    txn.commit().expect("commit resolution events");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn space_status_reports_resolution_counts_beside_failed_writes_across_restarts() {
    let data = tempfile::tempdir().unwrap();
    let (records, fresh) = create_space(data.path()).await;
    assert_eq!(
        (
            fresh.open_references,
            fresh.ambiguous_references,
            fresh.unkeyed_references,
            fresh.refused_facts
        ),
        (0, 0, 0, 0),
        "{fresh:?}"
    );

    record(
        &records,
        &[
            ResolutionEvent::ReferenceOpened,
            ResolutionEvent::ReferenceOpened,
            ResolutionEvent::ReferenceOpened,
            ResolutionEvent::ReferenceResolved,
            ResolutionEvent::AmbiguityRaised,
            ResolutionEvent::UnkeyedReferenceKept,
            ResolutionEvent::UnkeyedReferenceKept,
            ResolutionEvent::FactRefused,
            ResolutionEvent::FactRefused,
            ResolutionEvent::FactRefused,
        ],
    );

    let mut previous: Option<SpaceStatusResponse> = None;
    for _ in 0..2 {
        let server = start(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        let value = status(&mut client).await;
        assert_eq!(
            (
                value.open_references,
                value.ambiguous_references,
                value.unkeyed_references,
                value.refused_facts
            ),
            (2, 1, 2, 3),
            "{value:?}"
        );
        assert_eq!(value.failed_writes, 0, "resolution counts never fold in");
        assert!(value.settled, "open references are a settled state");
        assert!(
            value.quiescent,
            "ambiguous and unkeyed references hold no stage busy"
        );
        if let Some(previous) = previous {
            let previous = SpaceStatusResponse {
                processing_lag_budget: value.processing_lag_budget,
                ..previous
            };
            assert_eq!(value, previous, "the counts survive the restart unchanged");
        }
        previous = Some(value);
        drop(client);
        server.stop().await;
    }
}
