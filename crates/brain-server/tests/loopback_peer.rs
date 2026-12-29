#![cfg(target_os = "linux")]

mod support_derived;
mod support_harness;

use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

use brain_metadata::api_keys::bits;
use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};
use brain_protocol::ops::embed_credential::EmbedCredentialPutRequest;
use brain_protocol::{ErrorCodeWire, LlmCredentialPutRequest, RequestBody, ResponseBody};
use brain_server::config;
use brain_server::metrics::request::RequestMetrics;
use brain_server::network::connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, Topology,
};
use brain_server::network::routing::RoutingTable;
use brain_server::shard::BootNonce;
use support_derived::{Client, Space};
use support_harness::{start_with_real_keystore_and_provider, stub_dispatcher, ProviderKey};

const SPACE: Space = Space::new("loopback-peer", "credentials");
const ENDPOINT: &str = "https://api.openai.com/v1";
const FIXTURE_KEY: &str = "loopback-fixture-key";

async fn credential_puts(
    listen_on: &str,
    peer: Ipv4Addr,
    trust_loopback: bool,
) -> (ResponseBody, ResponseBody) {
    let data = tempfile::tempdir().expect("data directory");
    let mut server = start_with_real_keystore_and_provider(
        data.path(),
        stub_dispatcher(),
        ProviderKey {
            namespace: SPACE.namespace,
            provider: "openai",
            base_url: ENDPOINT,
            model: "fixture-model",
            api_key: FIXTURE_KEY,
        },
    )
    .await;
    let mut owner = Client::connect(&server, &[SPACE.namespace]).await;
    owner.create_space(SPACE, "operator").await;
    drop(owner);

    let topology = Topology {
        boot_nonce: BootNonce::from_clock(),
        connection_sequence: Arc::new(AtomicU64::new(1)),
        shards: Arc::new(server.handles.clone()),
        routing: Arc::new(arc_swap::ArcSwap::from_pointee(
            RoutingTable::new(1, Default::default()).expect("single-shard routing"),
        )),
        server_caps: Arc::new(ServerCapabilities::streaming_only(
            "brain-server/loopback-peer",
            vec![AuthMethod::Token],
        )),
        request_metrics: Arc::new(RequestMetrics::new()),
        auth_store: server.auth_store.clone(),
    };
    let (trigger, signal) = ShutdownSignal::channel();
    let listener = ConnectionListener::new(
        listen_on.parse().expect("listener address"),
        None,
        topology,
        Arc::new(ConnectionMetrics::default()),
        ConnectionLimits::default(),
        signal,
    )
    .with_loopback_confidential(trust_loopback)
    .bind()
    .expect("bind credential listener");
    server.data_plane_addr = SocketAddr::from((peer, listener.local_addr().port()));
    let handle = tokio::spawn(listener.serve());

    let token = server.mint(SPACE.namespace, SPACE.id(), bits::ALL);
    let mut client = Client::connect_with_token(&server, &token).await;
    let (_, llm) = client
        .call(RequestBody::LlmCredentialPut(LlmCredentialPutRequest {
            kind: "openai".into(),
            provider: "loopback-fixture".into(),
            base_url: ENDPOINT.into(),
            model: "fixture-model".into(),
            api_key: Some(FIXTURE_KEY.into()),
            act_as: None,
        }))
        .await;
    let (_, embed) = client
        .call(RequestBody::EmbedCredentialPut(EmbedCredentialPutRequest {
            provider: "unconfigured-fixture".into(),
            api_key: FIXTURE_KEY.into(),
            act_as: None,
        }))
        .await;
    drop(client);
    trigger.signal();
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("credential listener stops")
        .expect("listener task")
        .expect("listener result");
    server.stop().await;
    (llm, embed)
}

fn assert_transport_refusal((llm, embed): (ResponseBody, ResponseBody)) {
    for response in [llm, embed] {
        assert!(
            matches!(&response, ResponseBody::Error(error)
                if error.code == ErrorCodeWire::PermissionDenied
                    && error.message.contains("requires a TLS, mTLS or loopback connection")),
            "expected a confidential transport refusal, got {response:?}"
        );
    }
}

fn assert_transport_admission((llm, embed): (ResponseBody, ResponseBody)) {
    assert!(
        matches!(&llm, ResponseBody::LlmCredentialPut(response)
            if response.provider == "loopback-fixture"),
        "expected LLM credential registration, got {llm:?}"
    );
    assert!(
        matches!(&embed, ResponseBody::Error(error)
            if error.code == ErrorCodeWire::InvalidArgument
                && (error.message.contains("embed_provider_registry")
                    || error.message.contains("unknown embedding provider"))),
        "expected embedding provider validation, got {embed:?}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mapped_loopback_is_admitted_when_trusted() {
    assert_transport_admission(credential_puts("[::]:0", Ipv4Addr::LOCALHOST, true).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mapped_loopback_is_refused_when_untrusted() {
    assert_transport_refusal(credential_puts("[::]:0", Ipv4Addr::LOCALHOST, false).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mapped_non_loopback_is_refused_even_when_loopback_is_trusted() {
    let route = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).expect("bind IPv4 route probe");
    route.connect("192.0.2.1:9").expect("resolve IPv4 route");
    let SocketAddr::V4(addr) = route.local_addr().expect("local IPv4 address") else {
        panic!("IPv4 route returned a non-IPv4 socket address");
    };
    let peer = *addr.ip();
    assert!(!peer.is_loopback() && !peer.is_unspecified());
    assert_transport_refusal(credential_puts("[::]:0", peer, true).await);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn native_ipv4_loopback_is_admitted_when_trusted() {
    assert_transport_admission(credential_puts("0.0.0.0:0", Ipv4Addr::LOCALHOST, true).await);
}
