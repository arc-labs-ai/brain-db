#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::{EncodeRequest, ErrorCodeWire, RequestBody, ResponseBody, WaitMode};
use brain_server::config;

mod support_derived;
mod support_harness;

use support_derived::{Client, Space};

#[tokio::test]
async fn delegated_encode_requires_a_subject_and_direct_encode_succeeds() {
    let data = tempfile::tempdir().unwrap();
    let server = support_harness::start_with_real_keystore_drain_disabled(data.path()).await;
    let space = Space::new("tenant_subject", "dialogue");
    let mut service = Client::connect(&server, &[space.namespace]).await;
    service.create_space(space, "reader").await;

    let request = EncodeRequest {
        speaker: None,
        text: "A conversation turn".into(),
        session_id: 0,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: space.act_as(""),
        wait: WaitMode::Ack,
        allow_duplicates: true,
    };
    let (_, response) = service.call(RequestBody::Encode(request.clone())).await;
    let ResponseBody::Error(error) = response else {
        panic!("expected delegated ENCODE refusal, got {response:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
    assert_eq!(
        error.details.unwrap().field.as_deref(),
        Some("act_as.subject")
    );

    let token = server.mint(space.namespace, space.id(), bits::STANDARD_SPACE);
    let mut direct = Client::connect_with_token(&server, &token).await;
    let (_, response) = direct
        .call(RequestBody::Encode(EncodeRequest {
            act_as: None,
            ..request
        }))
        .await;
    assert!(matches!(response, ResponseBody::Encode(_)), "{response:?}");
    drop(direct);
    drop(service);
    server.stop().await;
}
