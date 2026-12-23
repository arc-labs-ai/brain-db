//! The recall fusion vocabulary shared by resident recall and its callers:
//! the retriever lanes, rank fusion, and the source- and fact-time window
//! checks.

pub mod filters;
pub mod fusion;
pub mod router;
