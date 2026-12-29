#[cfg(target_os = "linux")]
mod linux {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedError, EmbedFuture, VECTOR_DIM};
    use brain_protocol::envelope::request::{EncodeRequest, TxnBeginRequest, TxnCommitRequest};
    use brain_protocol::{RequestBody, ResponseBody, WaitMode};
    use criterion::{black_box, Criterion};
    use redb::{ReadableTableMetadata, TableDefinition};
    use tokio::runtime::Runtime;

    use crate::support_derived::{active_records, Client};
    use crate::support_exchange::{connect, recall, request, SESSION, SPACE, SUBJECT};
    use crate::support_harness::{start_with_real_keystore_with_dispatcher_drain_disabled, Server};

    const TURNS: usize = 10_000;
    const SAMPLES: usize = 1_000;
    const CUE: &str = "quasar";

    struct LexicalBenchmarkDispatcher;

    impl Dispatcher for LexicalBenchmarkDispatcher {
        fn embed<'a>(&'a self, text: &'a str) -> EmbedFuture<'a> {
            Box::pin(async move {
                if text == CUE {
                    return Err(EmbedError::ProviderTransport {
                        provider: "exchange-benchmark",
                        detail: "benchmark uses lexical recall".into(),
                    });
                }
                Ok([0.0; VECTOR_DIM])
            })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            Box::pin(async move {
                let mut vectors = Vec::with_capacity(texts.len());
                for text in texts {
                    vectors.push(self.embed(text).await?);
                }
                Ok(vectors)
            })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    async fn boot(data: &Path) -> (Server, Client) {
        let server = start_with_real_keystore_with_dispatcher_drain_disabled(
            data,
            Arc::new(LexicalBenchmarkDispatcher),
        )
        .await;
        let client = connect(&server).await;
        (server, client)
    }

    type Posting = ([u8; 16], [u8; 16]);
    type Ordinal = (u64, [u8; 16]);

    fn index_bytes(data: &Path) -> u64 {
        let (_, records) = active_records(data, SPACE, None);
        let db = brain_metadata::MetadataDb::open(records).expect("open stopped generation");
        let txn = db.read_txn().expect("read exchange tables");
        let reverse = txn
            .open_table(TableDefinition::<Posting, ()>::new("__exchange_by_member"))
            .expect("read reverse index");
        let ordinals = txn
            .open_table(TableDefinition::<[u8; 28], Ordinal>::new(
                "__session_ordinals",
            ))
            .expect("read session ordinals");
        reverse.stats().expect("reverse index stats").stored_bytes()
            + ordinals
                .stats()
                .expect("ordinal index stats")
                .stored_bytes()
    }

    fn rss_kib() -> u64 {
        let status = std::fs::read_to_string("/proc/self/status").expect("read process status");
        status
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))
            .expect("status VmRSS")
            .split_whitespace()
            .next()
            .expect("RSS in KiB")
            .parse()
            .expect("parse RSS")
    }

    fn measure(
        group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
        runtime: &Runtime,
        data: &Path,
        name: &str,
        hydrated: bool,
    ) -> (Duration, u64) {
        let (server, mut client) = runtime.block_on(boot(data));
        let req = request(CUE, 10);
        for _ in 0..50 {
            let hits = runtime.block_on(recall(&mut client, req.clone()));
            assert_eq!(hits.len(), 10);
            assert_eq!(hits.iter().any(|h| h.exchange.len() > 1), hydrated);
        }
        group.bench_function(name, |b| {
            b.iter(|| black_box(runtime.block_on(recall(&mut client, req.clone()))))
        });
        let mut samples = Vec::with_capacity(SAMPLES);
        for _ in 0..SAMPLES {
            let call = req.clone();
            let start = Instant::now();
            black_box(runtime.block_on(recall(&mut client, call)));
            samples.push(start.elapsed());
        }
        samples.sort_unstable();
        let rss = rss_kib();
        drop(client);
        runtime.block_on(server.stop());
        (samples[SAMPLES * 99 / 100 - 1], rss)
    }

    async fn seed_corpus(client: &mut Client) {
        const BATCH_TURNS: usize = 50;
        for start in (0..TURNS).step_by(BATCH_TURNS) {
            let txn_id = *uuid::Uuid::now_v7().as_bytes();
            let (_, begun) = client
                .call(RequestBody::TxnBegin(TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 60,
                    act_as: SPACE.act_as(SUBJECT),
                }))
                .await;
            assert!(matches!(begun, ResponseBody::TxnBegin(_)), "{begun:?}");
            let end = (start + BATCH_TURNS).min(TURNS);
            for i in start..end {
                let term = if i % 101 == 0 { CUE } else { "conversation" };
                let (_, written) = client
                    .call(RequestBody::Encode(EncodeRequest {
                        source_context: None,
                        text: format!("{term} turn {i}: a brief exchange about the schedule"),
                        session_id: SESSION,
                        txn_id: Some(txn_id),
                        act_as: SPACE.act_as(SUBJECT),
                        wait: WaitMode::Ack,
                        allow_duplicates: true,
                    }))
                    .await;
                assert!(matches!(written, ResponseBody::Encode(_)), "{written:?}");
            }
            let (_, committed) = client
                .call(RequestBody::TxnCommit(TxnCommitRequest {
                    txn_id,
                    act_as: None,
                }))
                .await;
            let ResponseBody::TxnCommit(committed) = committed else {
                panic!("commit benchmark turns: {committed:?}");
            };
            assert_eq!(committed.operations_applied as usize, end - start);
        }
    }

    pub fn run(c: &mut Criterion) {
        let runtime = Runtime::new().expect("benchmark runtime");
        let data = tempfile::tempdir().expect("isolated benchmark data");
        runtime.block_on(async {
            let (server, mut client) = boot(data.path()).await;
            client.create_space(SPACE, SUBJECT).await;
            seed_corpus(&mut client).await;
            drop(client);
            server.stop().await;
        });
        let bytes = index_bytes(data.path());
        let (_, records) = active_records(data.path(), SPACE, None);
        let linked_records = data.path().join("linked-records.redb");
        std::fs::copy(&records, &linked_records).expect("save linked fixture");
        crate::support_exchange::clear_exchange_links(data.path());

        let mut group = c.benchmark_group("exchange_warm_10k");
        let (baseline, baseline_rss) =
            measure(&mut group, &runtime, data.path(), "singleton", false);
        std::fs::copy(linked_records, records).expect("restore linked fixture");
        let (hydrated, hydrated_rss) =
            measure(&mut group, &runtime, data.path(), "neighbours", true);
        group.finish();

        println!(
            "exchange_warm_10k: singleton_p99_us={:.1} neighbours_p99_us={:.1} added_p99_us={:.1} singleton_rss_kib={} neighbours_rss_kib={} rss_delta_kib={} index_bytes_per_turn={:.2}",
            baseline.as_secs_f64() * 1e6,
            hydrated.as_secs_f64() * 1e6,
            (hydrated.as_secs_f64() - baseline.as_secs_f64()) * 1e6,
            baseline_rss,
            hydrated_rss,
            i128::from(hydrated_rss) - i128::from(baseline_rss),
            bytes as f64 / TURNS as f64
        );
    }
}

#[cfg(target_os = "linux")]
use brain_server::config;
#[cfg(target_os = "linux")]
#[path = "../tests/support_derived/mod.rs"]
mod support_derived;
#[cfg(target_os = "linux")]
#[path = "../tests/support_exchange/mod.rs"]
mod support_exchange;
#[cfg(target_os = "linux")]
#[path = "../tests/support_harness/mod.rs"]
mod support_harness;

#[cfg(target_os = "linux")]
criterion::criterion_group!(benches, linux::run);
#[cfg(target_os = "linux")]
criterion::criterion_main!(benches);

#[cfg(not(target_os = "linux"))]
fn main() {}
