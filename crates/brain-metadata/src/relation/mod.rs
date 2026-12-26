//! Relation metadata: CRUD, BFS traversal, relation-type interning.

mod edge_log;
pub mod filter;
pub mod ops;
mod purge;
pub mod qnames;
pub mod traversal;
pub mod types;

pub use edge_log::{
    edge_by_origin_scope_bounds, edge_log_scope_bounds, EdgeLogEntry, EdgeLogKey, RelationOrder,
    EDGE_LOG_BY_ORIGIN_TABLE, EDGE_LOG_TABLE,
};

pub use purge::purge_relation;
