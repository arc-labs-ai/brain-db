//! Native SPACE_CREATE extraction mode over a real placement catalog and keystore.

#![cfg(target_os = "linux")]

use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
use brain_protocol::{ErrorCodeWire, ExtractionMode, SpaceCreateRequest};
use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space};
use support_harness::start_with_real_keystore;

const TENANT: &str = "tenant-space-extraction-mode";
const SUBJECT: &str = "space-owner";
const DISABLED: Space = Space::new(TENANT, "disabled");
const DEFAULT: Space = Space::new(TENANT, "default");

async fn create(client: &mut Client, scope: Space, extraction: ExtractionMode) -> ResponseBody {
    let (_, response) = client
        .call(RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: scope.act_as(SUBJECT),
            extraction,
        }))
        .await;
    response
}

fn assert_created(response: ResponseBody, expected: bool) {
    let ResponseBody::SpaceCreate(created) = response else {
        panic!("SPACE_CREATE failed: {response:?}");
    };
    assert_eq!(created.created, expected);
}

fn assert_extraction_refused(response: ResponseBody) {
    let ResponseBody::Error(error) = response else {
        panic!("SPACE_CREATE accepted a different extraction mode: {response:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
    assert_eq!(
        error.details.and_then(|details| details.field).as_deref(),
        Some("extraction")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn space_extraction_mode_is_fixed_at_create() {
    let data = tempfile::tempdir().expect("isolated data directory");
    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;

    assert_created(
        create(&mut client, DISABLED, ExtractionMode::Disabled).await,
        true,
    );
    assert_created(
        create(&mut client, DISABLED, ExtractionMode::Disabled).await,
        false,
    );
    assert_extraction_refused(create(&mut client, DISABLED, ExtractionMode::Enabled).await);
    drop(client);
    server.stop().await;

    let server = start_with_real_keystore(data.path()).await;
    let mut client = Client::connect(&server, &[TENANT]).await;
    assert_created(
        create(&mut client, DISABLED, ExtractionMode::Disabled).await,
        false,
    );
    // Enabled is omitted by the SPACE_CREATE wire serializer.
    assert_created(
        create(&mut client, DEFAULT, ExtractionMode::Enabled).await,
        true,
    );
    assert_extraction_refused(create(&mut client, DEFAULT, ExtractionMode::Disabled).await);
    drop(client);
    server.stop().await;
}
