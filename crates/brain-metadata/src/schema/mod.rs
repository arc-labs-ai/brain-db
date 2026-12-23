//! Namespace-scoped schema metadata: declarations on disk, predicate
//! interning, schema-apply orchestration.

pub mod apply;
pub mod declared;
pub mod hierarchy;
pub mod kind;
pub mod predicate;
pub mod qnames;
pub mod store;

#[cfg(all(test, not(miri)))]
mod vocabulary_order_tests;
