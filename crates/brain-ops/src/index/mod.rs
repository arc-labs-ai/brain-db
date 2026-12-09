//! Per-shard index helpers — graph + semantic retrievers and the
//! tantivy text indexer. Index code lives here (not in `ops/` or
//! `writer/`) because retriever / indexer concerns are orthogonal to
//! both wire-opcode handling and the write engine.

pub mod frame_reader;
pub mod graph_retriever;
pub mod hype_contribution;
pub mod read_trace;
pub mod scan_plan;
pub mod semantic_retriever;
mod similarity;
pub mod space_scan;
pub mod text_indexer;
