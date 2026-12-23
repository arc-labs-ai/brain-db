//! Relation metadata: CRUD, BFS traversal, relation-type interning.

mod edge_log;
pub mod filter;
pub mod ops;
pub mod qnames;
pub mod traversal;
pub mod types;

pub use edge_log::{
    edge_log_scope_bounds, EdgeLogEntry, EdgeLogKey, RelationOrder, EDGE_LOG_TABLE,
};
