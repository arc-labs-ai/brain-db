pub const SCAN_ROWS: u64 = 4096;
pub const LEXICAL_CANDIDATES: u64 = 65_536;
/// Maximum number of memories requested by one recall.
pub const MAX_RECALL_RESULTS: u32 = 1000;
pub const STATEMENT_CANDIDATES: u64 = MAX_RECALL_RESULTS as u64;
/// Maximum statement evidence lookups per recall. Exhaustion stops only the statement lane.
pub const STATEMENT_EVIDENCE_LOOKUPS: usize = 64;
/// Maximum decoded statement citations per recall. Exhaustion stops only the statement lane.
pub const STATEMENT_DECODED_CITATIONS: usize = 4_096;
pub const CANDIDATES: u64 = SCAN_ROWS + LEXICAL_CANDIDATES + STATEMENT_CANDIDATES;
pub const TEXT_BYTES: u64 = 8 * 1024 * 1024;
pub const RETURNED_EDGES: u64 = 4096;

pub const GRAPH_SEEDS: usize = 3;
pub const GRAPH_DEPTH: usize = 1;
pub const GRAPH_FANOUT: usize = 200;
pub const GRAPH_EDGE_ENTRIES: usize = RETURNED_EDGES as usize;
/// Rows one declared cell may hold for claim recall; equal to the cell read cap.
pub const CLAIM_ROWS: usize = crate::resolution::CELL_ROW_CAP;
pub const TXN_OVERLAY_ENTRIES: usize = 4096;
/// Claims one hit's stale-evidence check reads. A hit evidencing more claims
/// is never flagged stale.
pub const STALE_EVIDENCE_CLAIMS: usize = 32;
/// Maximum number of `DerivedFrom` edges used to assess one summary's coverage.
pub const CONSOLIDATED_SOURCES: usize = 32;
