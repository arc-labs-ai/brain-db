pub const SCAN_ROWS: u64 = 4096;
pub const LEXICAL_CANDIDATES: u64 = 65_536;
pub const CANDIDATES: u64 = SCAN_ROWS + LEXICAL_CANDIDATES;
pub const TEXT_BYTES: u64 = 8 * 1024 * 1024;
pub const RETURNED_EDGES: u64 = 4096;

pub const GRAPH_SEEDS: usize = 3;
pub const GRAPH_DEPTH: usize = 1;
pub const GRAPH_FANOUT: usize = 200;
pub const GRAPH_EDGE_ENTRIES: usize = RETURNED_EDGES as usize;
pub const CLAIM_ROWS: usize = 256;
pub const TXN_OVERLAY_ENTRIES: usize = 4096;
