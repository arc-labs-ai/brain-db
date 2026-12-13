#![cfg(all(target_os = "linux", feature = "wal-crash-test-hooks"))]

use std::process::Command;
use std::time::Duration;

use brain_server::config;

mod support_derived;
mod support_exchange;
mod support_harness;

use support_exchange::{boot, connect, exchange, hit, recall, request, turn, SPACE, SUBJECT};

const CHILD_ENV: &str = "BRAIN_EXCHANGE_CRASH_DATA";
const MARKER: &str = "exchange-post-sync.marker";

#[tokio::test]
async fn interrupted_exchange_publication_replays_deterministically() {
    if let Some(data) = std::env::var_os(CHILD_ENV) {
        let data = std::path::PathBuf::from(data);
        let marker = data.join(MARKER);
        let server = support_harness::start_with_real_keystore_with_dispatcher_paused_after_sync(
            &data,
            &marker,
            support_harness::stub_dispatcher(),
            brain_server::shard::ShardSpawnConfig::with_fixture_extractor_drain_disabled,
        )
        .await;
        let mut client = connect(&server).await;
        tokio::select! {
            id = turn(&mut client, "conversation reply") => panic!("ENCODE {id} acknowledged before publication"),
            () = async {
                while !marker.is_file() {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            } => std::process::exit(0),
        }
    }

    let data = tempfile::tempdir().expect("isolated crash data");
    let (server, mut client) = boot(data.path()).await;
    client.create_space(SPACE, SUBJECT).await;
    let anchor = turn(&mut client, "conversation anchor").await;
    exchange(
        hit(
            &recall(&mut client, request("conversation anchor", 10)).await,
            anchor,
        ),
        &[anchor],
    );
    drop(client);
    server.stop().await;

    let mut child = Command::new(std::env::current_exe().expect("test executable"))
        .args([
            "--exact",
            "interrupted_exchange_publication_replays_deterministically",
            "--nocapture",
        ])
        .env(CHILD_ENV, data.path())
        .spawn()
        .expect("start crash child");
    let started = std::time::Instant::now();
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll crash child") {
            break status;
        }
        if started.elapsed() >= Duration::from_secs(60) {
            child.kill().expect("kill stalled crash child");
            child.wait().expect("reap stalled crash child");
            panic!("child did not reach the post-sync hook");
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    };
    assert!(status.success(), "crash child exited with {status}");
    assert!(data.path().join(MARKER).is_file());

    let mut replayed = None;
    for _ in 0..2 {
        let (server, mut client) = boot(data.path()).await;
        let hits = recall(&mut client, request("conversation", 10)).await;
        let replies: Vec<_> = hits
            .iter()
            .filter(|hit| hit.text == "conversation reply")
            .collect();
        assert_eq!(replies.len(), 1);
        let reply = replies[0].memory_id;
        if let Some(replayed) = replayed {
            assert_eq!(reply, replayed);
        }
        replayed = Some(reply);
        exchange(hit(&hits, anchor), &[anchor, reply]);
        exchange(replies[0], &[anchor, reply]);
        drop(client);
        server.stop().await;
    }
}
