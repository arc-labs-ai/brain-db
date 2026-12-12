use std::fmt::{self, Display, Write};
use std::time::Duration;

/// Live bytes owned by a component, including intentionally preallocated storage.
pub trait MemoryFootprint {
    fn memory_bytes(&self) -> u64;
}

#[derive(Clone, Copy)]
pub enum Work {
    Foreground,
    Worker,
    Derivation,
    Flush,
    Maintenance,
}

impl Work {
    fn label(self) -> &'static str {
        match self {
            Self::Foreground => "foreground",
            Self::Worker => "worker",
            Self::Derivation => "derivation",
            Self::Flush => "flush",
            Self::Maintenance => "maintenance",
        }
    }
}

#[derive(Clone, Copy)]
pub enum Structure {
    Records,
    Vectors,
    Hnsw,
    Lexical,
    Graph,
    Caches,
    Queues,
    Receipts,
    WalBuffers,
    Reserved,
}

impl Structure {
    fn label(self) -> &'static str {
        match self {
            Self::Records => "records",
            Self::Vectors => "vectors",
            Self::Hnsw => "hnsw",
            Self::Lexical => "lexical",
            Self::Graph => "graph",
            Self::Caches => "caches",
            Self::Queues => "queues",
            Self::Receipts => "receipts",
            Self::WalBuffers => "wal_buffers",
            Self::Reserved => "reserved",
        }
    }
}

#[derive(Clone, Copy)]
pub enum ResourceShard {
    Shard(usize),
    Global,
}

impl Display for ResourceShard {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shard(index) => index.fmt(out),
            Self::Global => out.write_str("global"),
        }
    }
}

pub struct ResourceMetrics;

impl ResourceMetrics {
    pub fn write_headers(out: &mut impl Write) -> fmt::Result {
        writeln!(
            out,
            "# HELP brain_busy_seconds_total Executor time spent doing work."
        )?;
        writeln!(out, "# TYPE brain_busy_seconds_total counter")?;
        writeln!(
            out,
            "# HELP brain_memory_bytes Bytes held by each structure."
        )?;
        writeln!(out, "# TYPE brain_memory_bytes gauge")
    }

    pub fn write_busy(
        out: &mut impl Write,
        shard: ResourceShard,
        work: Work,
        total: Duration,
    ) -> fmt::Result {
        writeln!(
            out,
            "brain_busy_seconds_total{{shard=\"{shard}\",work=\"{}\"}} {}",
            work.label(),
            total.as_secs_f64()
        )
    }

    pub fn write_memory(
        out: &mut impl Write,
        shard: ResourceShard,
        structure: Structure,
        bytes: u64,
    ) -> fmt::Result {
        writeln!(
            out,
            "brain_memory_bytes{{shard=\"{shard}\",structure=\"{}\"}} {bytes}",
            structure.label()
        )
    }
}
