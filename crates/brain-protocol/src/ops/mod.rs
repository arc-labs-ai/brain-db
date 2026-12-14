//! Per-domain wire ops: one file per capability, each holding the
//! request, response, and per-op view types together. The grouping is
//! by business noun (memory, entity, statement, relation, query,
//! procedural, txn, subscribe, admin, extractor, llm_credential), not by
//! wire direction. Schema-DSL ops live under `crate::schema::ops`;
//! connection-lifecycle ops live under `crate::connection`.

pub mod admin;
pub mod assertion_read;
pub mod capabilities;
pub mod embed_credential;
pub mod entity;
pub mod extractor;
pub mod graph;
pub mod llm_credential;
pub mod memory;
pub mod procedural;
pub mod query;
pub mod receipt_lookup;
pub mod relation;
pub mod session;
pub mod space;
pub mod space_state;
pub mod statement;
pub mod subscribe;
pub mod txn;
