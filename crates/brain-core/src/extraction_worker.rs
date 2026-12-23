//! Facts shared by the entity-extraction worker, its client in the server and
//! the in-process classifier: the wire limits of the worker protocol and the
//! text window the shipped entity model reads.

/// Largest frame either side of the extraction-worker socket writes or reads.
pub const MAX_FRAME: usize = 2 * 1024 * 1024;
/// Most labels one memory of a request carries.
pub const MAX_MEMORY_LABELS: usize = 256;
/// Most labels one request carries across its memories.
pub const MAX_BATCH_LABELS: usize = 4096;

/// Tokens one entity-model pass reads: the GLiNER2 long-document chunk size,
/// `chunk_size=384` in `extract_entities_long`
/// (<https://github.com/fastino-ai/GLiNER2>, README, long documents).
pub const WINDOW_TOKENS: usize = 384;

/// Words the next window re-reads from a window of `window_words` words:
/// half of it. A span is found only when both its boundaries fall in one
/// window, so every span of at most half a window lies whole in some window.
#[must_use]
pub const fn window_overlap_words(window_words: usize) -> usize {
    window_words / 2
}

#[cfg(test)]
mod tests {
    use super::window_overlap_words;

    /// Windows of `words` words that advance by `words - overlap` cover every
    /// span of at most half a window inside a single window, and always move.
    #[test]
    fn every_span_of_at_most_half_a_window_lies_in_one_window() {
        for words in 1..=64usize {
            let step = words - window_overlap_words(words);
            assert!(step >= 1);
            let text = 4 * words;
            let starts: Vec<usize> = (0..text).step_by(step).collect();
            for len in 1..=words.div_ceil(2) {
                for first in 0..=text - len {
                    assert!(
                        starts
                            .iter()
                            .any(|&s| s <= first && first + len <= s + words),
                        "window {words}, span {first}+{len}"
                    );
                }
            }
        }
    }
}
