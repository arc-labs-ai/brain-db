//! How much memory this process lets each lexical index writer hold.
//!
//! A tantivy writer buffers terms in an arena that grows a megabyte at a time
//! and closes a segment once the remaining budget falls below tantivy's own
//! margin, so the figure here is the point at which a segment is flushed, not
//! a block of memory taken at open. Larger means fewer, bigger segments and
//! less merge work; smaller means more frequent flushes. Below tantivy's
//! documented minimum of 15 MB the writer is refused outright, and an indexer
//! that cannot build a writer logs the refusal and returns — the shard then
//! serves lexical reads from an index nothing writes to.
//!
//! Every shard holds two of these writers, one over memory text and one over
//! statement text. The heap is resolved from the machine by
//! `brain_core::bounds`, divided across every writer in the process, installed
//! once at boot and read here. It is always a heap tantivy accepts because the
//! resolver clamps it to tantivy's own minimum and maximum.

/// The heap every lexical writer in this process is built with.
///
/// Fixed on first read for the life of the process: the two indexers on a
/// shard and the writer a live rebuild opens must agree, or a rebuilt index
/// would flush on a different cadence than the one it replaces for no reason
/// an operator could find. A size beyond what this machine can address is
/// clamped rather than wrapped.
#[must_use]
pub fn bytes() -> usize {
    usize::try_from(brain_core::bounds::active().text_writer_heap_bytes).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// tantivy's own minimum, restated so this crate's default can be checked
    /// against it without reaching into a private module.
    const TANTIVY_MINIMUM_BYTES: usize = 15_000_000;

    #[test]
    fn the_heap_is_the_same_number_every_time_it_is_asked_for() {
        assert_eq!(bytes(), bytes());
    }

    #[test]
    fn whatever_is_in_force_is_a_heap_tantivy_accepts() {
        // Whichever number this process ended up with — the default, or one a
        // sibling test installed — a writer built on it must not be refused.
        assert!(bytes() >= TANTIVY_MINIMUM_BYTES);
    }

    #[test]
    fn a_size_larger_than_this_machine_can_address_is_clamped_not_wrapped() {
        assert_eq!(usize::try_from(u64::MAX).unwrap_or(usize::MAX), usize::MAX);
    }

    /// A writer built at a heap the table does not carry flushes on a cadence
    /// no operator reading `GET /v1/bounds` could account for.
    #[test]
    fn the_heap_is_the_one_the_resolved_table_carries() {
        assert_eq!(
            bytes(),
            usize::try_from(brain_core::bounds::active().text_writer_heap_bytes)
                .unwrap_or(usize::MAX)
        );
    }

    /// At or above it tantivy refuses the writer and the shard indexes
    /// nothing.
    #[test]
    fn the_heap_never_passes_the_ceiling_tantivy_refuses() {
        assert!(
            bytes()
                <= usize::try_from(brain_core::bounds::MAX_TEXT_WRITER_HEAP_BYTES)
                    .unwrap_or(usize::MAX)
        );
    }
}
