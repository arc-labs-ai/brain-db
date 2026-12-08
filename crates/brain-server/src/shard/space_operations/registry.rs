//! The per-(namespace, space) owner registry: each resident space generation
//! is owned by its own slot, and writes to a space are serialised through that
//! slot's lane while reads go straight to its published generation.
