//! The lexical writer heap the resolved sizing table carries is the one every
//! writer is built with.
//!
//! Its own test binary, because the table is installed once per process: a
//! test sharing a binary with another that had already read the heap could
//! never observe an install taking effect.

use brain_ops::index::text_indexer::writer_heap;

#[test]
fn the_installed_heap_is_the_one_in_force() {
    let installed = 23_000_000u64;
    let bounds = brain_core::bounds::MachineBounds {
        text_writer_heap_bytes: installed,
        ..brain_core::bounds::MachineBounds::default()
    };
    assert!(
        brain_core::bounds::install(bounds),
        "nothing has sized this process yet, so this call is the one that does"
    );
    assert_eq!(
        writer_heap::bytes(),
        usize::try_from(installed).expect("a plausible heap"),
        "a writer is built with the heap the process was sized for, not a compiled-in figure"
    );

    let second = brain_core::bounds::MachineBounds {
        text_writer_heap_bytes: 99_000_000,
        ..bounds
    };
    assert!(
        !brain_core::bounds::install(second),
        "a second install is refused: writers built before it would hold the first figure"
    );
    assert_eq!(
        writer_heap::bytes(),
        usize::try_from(installed).expect("a plausible heap"),
        "the refused install did not displace the figure in force"
    );
}
