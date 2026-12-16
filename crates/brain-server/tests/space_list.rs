//! Native SPACE_LIST over a real placement catalog and keystore.

#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{ActAs, SpaceCreateRequest, SpaceDeleteRequest, SpaceListRequest};
use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space};
use support_harness::start_with_real_keystore;

const TENANT: &str = "tenant-space-list";
const OTHER_TENANT: &str = "tenant-space-list-other";
const SUBJECT: &str = "list-reader";
const ACTIVE: Space = Space::new(TENANT, "active");
const RETIRED: Space = Space::new(TENANT, "retired");

async fn list(client: &mut Client, scope: Space, limit: u32) -> Vec<String> {
    let request = RequestBody::SpaceList(SpaceListRequest {
        limit,
        act_as: scope.act_as(SUBJECT),
    });
    let (_, response) = client.call(request).await;
    let ResponseBody::SpaceList(listed) = response else {
        panic!("SPACE_LIST failed: {response:?}");
    };
    assert!(listed.cross_shard_complete);
    listed.spaces.into_iter().map(|row| row.space).collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_created_spaces_and_excludes_retired_spaces_across_restart() {
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    client.create_space(ACTIVE, SUBJECT).await;
    client.create_space(RETIRED, SUBJECT).await;

    let mut before = list(&mut client, ACTIVE, 10).await;
    before.sort_unstable();
    assert_eq!(before, [ACTIVE.name, RETIRED.name]);

    let (_, response) = client
        .call(RequestBody::SpaceDelete(SpaceDeleteRequest {
            act_as: RETIRED.act_as(SUBJECT),
        }))
        .await;
    let ResponseBody::SpaceDelete(deleted) = response else {
        panic!("SPACE_DELETE failed: {response:?}");
    };
    assert!(deleted.existed);
    assert_eq!(list(&mut client, ACTIVE, 10).await, [ACTIVE.name]);
    drop(client);
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    assert_eq!(list(&mut client, ACTIVE, 10).await, [ACTIVE.name]);
    drop(client);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn lists_only_the_callers_namespace() {
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut first = Client::connect(&server, &[TENANT]).await;
    let mut second = Client::connect(&server, &[OTHER_TENANT]).await;
    let other = Space::new(OTHER_TENANT, "other-active");
    first.create_space(ACTIVE, SUBJECT).await;
    second.create_space(other, SUBJECT).await;

    assert_eq!(list(&mut first, ACTIVE, 10).await, [ACTIVE.name]);
    assert_eq!(list(&mut second, other, 10).await, [other.name]);
    drop((first, second));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn honors_requested_limit_and_cap_in_stable_order() {
    const CAP: usize = 1_000;

    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    for index in 0..=CAP {
        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: Some(ActAs {
                namespace: TENANT.into(),
                space: format!("space-{index:04}"),
                subject: SUBJECT.into(),
                grant: bits::STANDARD_SPACE,
            }),
            extraction: brain_protocol::ExtractionMode::Enabled,
        });
        let (_, response) = client.call(request).await;
        assert!(
            matches!(&response, ResponseBody::SpaceCreate(created) if created.created),
            "SPACE_CREATE failed for space {index}: {response:?}"
        );
    }

    let scope = Space::new(TENANT, "space-0000");
    let capped = list(&mut client, scope, u32::MAX).await;
    assert_eq!(capped.len(), CAP);
    assert_eq!(list(&mut client, scope, u32::MAX).await, capped);
    assert_eq!(list(&mut client, scope, 0).await, capped);
    assert_eq!(list(&mut client, scope, 3).await, capped[..3]);
    drop(client);
    server.stop().await;
}
