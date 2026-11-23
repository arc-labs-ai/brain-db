//! Admin HTTP handlers for `space`.
//!
//! `DELETE /v1/spaces/{id}` is live: it drives the `SPACE_DELETE`
//! cascade on every shard. The two read routes — `GET /v1/spaces` and
//! `GET /v1/spaces/{id}` — answer `501`: both need a space_id
//! secondary index that does not exist.

mod by_id;
mod list;

pub use by_id::by_id;
pub use list::list;
