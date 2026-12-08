//! Schema overlays declared per space.
//!
//! A space's schema lives in its own generation, scoped to that space, so the
//! predicates its claims and extractions intern carry the cardinality and
//! volatility the space declared. Each upload, replace or drop is one
//! `SpaceSchema` WAL record carrying the validated schema and the validator
//! version that accepted it; replay applies the record and never re-validates
//! text, so a newer validator cannot change history.
//!
//! A record names the version it expects to create. The apply refuses when
//! the space's next version is a different one, and a repeat of the request
//! id is answered from its receipt.

/// How an overlay combines with the space's active schema.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpaceSchemaMode {
    /// Add the declarations to the active schema.
    Merge,
    /// The declarations become the whole active schema.
    Replace,
    /// Remove the named declarations from the active schema.
    Drop { qualified_names: Vec<String> },
}

/// How applying a schema record ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceSchemaOutcome {
    /// The record created this schema version for the space.
    Applied { version: u32 },
    /// The receipt already held this request; the version it created is
    /// returned and nothing changed.
    ExactRepeat { version: u32 },
}
