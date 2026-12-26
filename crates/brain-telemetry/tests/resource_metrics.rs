use std::time::Duration;

use brain_telemetry::{ResourceMetrics, ResourceShard, Structure, Work};

#[test]
fn resource_exposition_uses_only_contract_labels() {
    let mut exposition = String::new();
    ResourceMetrics::write_headers(&mut exposition).unwrap();
    for work in [
        Work::Foreground,
        Work::Worker,
        Work::Derivation,
        Work::Flush,
        Work::Maintenance,
    ] {
        ResourceMetrics::write_busy(
            &mut exposition,
            ResourceShard::Shard(2),
            work,
            Duration::from_millis(250),
        )
        .unwrap();
    }
    for structure in [
        Structure::Records,
        Structure::Vectors,
        Structure::Hnsw,
        Structure::Lexical,
        Structure::Graph,
        Structure::Caches,
        Structure::Queues,
        Structure::Receipts,
        Structure::WalBuffers,
        Structure::Reserved,
    ] {
        ResourceMetrics::write_memory(&mut exposition, ResourceShard::Global, structure, 1024)
            .unwrap();
    }
    let samples: Vec<_> = exposition
        .lines()
        .filter(|line| !line.starts_with('#'))
        .collect();
    assert_eq!(
        samples,
        [
            r#"brain_busy_seconds_total{shard="2",work="foreground"} 0.25"#,
            r#"brain_busy_seconds_total{shard="2",work="worker"} 0.25"#,
            r#"brain_busy_seconds_total{shard="2",work="derivation"} 0.25"#,
            r#"brain_busy_seconds_total{shard="2",work="flush"} 0.25"#,
            r#"brain_busy_seconds_total{shard="2",work="maintenance"} 0.25"#,
            r#"brain_memory_bytes{shard="global",structure="records"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="vectors"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="hnsw"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="lexical"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="graph"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="caches"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="queues"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="receipts"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="wal_buffers"} 1024"#,
            r#"brain_memory_bytes{shard="global",structure="reserved"} 1024"#,
        ]
    );
}
