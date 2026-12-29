//! Wire-opcode handlers, one module per operation or per family of
//! closely-related operations.
//!
//! Engine code (`writer`, `apply`, `write`, `index`) and the shared
//! infrastructure (`context`, `dispatch`, `error`, `state`) live
//! outside this module.

pub mod capabilities;
pub mod cursor;
pub mod embed_credential;
pub mod encode;
pub mod entity;
pub mod extractor_admin;
pub mod forget;
pub mod graph_fetch;
pub mod limits;
pub mod link;
pub mod list_page;
pub mod llm_credential;
pub mod memory_inspect;
pub mod memory_list;
pub mod plan;
pub mod procedural;
pub mod query;
pub mod reason;
pub mod recall;
pub mod relation;
pub mod restore;
pub mod schema;
pub mod schema_drop;
pub mod schema_replace;
pub mod schema_scope;
pub mod schema_wire;
pub mod session;
pub mod space;
pub mod statement;
pub mod subscribe;
pub mod txn;
// Private: each of these holds one piece of shared ground that only
// sibling handlers ever need, so the module stays inside the `handlers`
// tree rather than widening the crate's surface.
mod currency;
pub use currency::{contest_in, require_currency_move_as, require_tier_over, Contest};
mod events;
mod memory_detail;
pub use memory_detail::{
    memory_detail_in, visible_memory_in, MemoryDetail, MemoryDetailError, VisibleMemory,
};
mod hype_vectors;
pub use hype_vectors::{HypeCleanup, HypeWorkerError};

mod memory_similar;
pub use memory_similar::{MemorySimilar, SimilarMemory};

mod memory_speakers;
pub use memory_speakers::memory_speakers_in;
