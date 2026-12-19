use brain_core::nodes::assertion_derivation::{ComposeFailure, MAX_COMPOSE_WINDOWS};
use brain_core::time::Span;
use unicode_segmentation::UnicodeSegmentation;

pub const DEFAULT_COMPOSE_WINDOW_TOKENS: u32 = 4096;

/// The source-token threshold for making sentence-aligned compose units.
#[derive(Clone, Copy)]
pub struct ComposeWindowLimits {
    tokens: usize,
    max_windows: usize,
}

impl ComposeWindowLimits {
    #[must_use]
    pub fn for_prompt(input_tokens: usize, _parallelism: usize) -> Self {
        Self {
            tokens: input_tokens.max(1),
            max_windows: MAX_COMPOSE_WINDOWS,
        }
    }

    #[must_use]
    pub fn new(tokens: usize, max_windows: usize, _parallelism: usize) -> Self {
        Self {
            tokens: tokens.max(1),
            max_windows: max_windows.clamp(1, MAX_COMPOSE_WINDOWS),
        }
    }
}

pub fn sentence_spans(text: &str) -> impl Iterator<Item = Span> + '_ {
    let mut offset = 0;
    text.split_sentence_bounds().filter_map(move |sentence| {
        let start = offset + sentence.len() - sentence.trim_start().len();
        let end = offset + sentence.trim_end().len();
        offset += sentence.len();
        Span::new(start.try_into().ok()?, end.try_into().ok()?).ok()
    })
}

pub struct CodePoints(Vec<usize>);

impl CodePoints {
    pub fn new(text: &str) -> Self {
        Self(
            text.char_indices()
                .map(|(index, _)| index)
                .chain(std::iter::once(text.len()))
                .collect(),
        )
    }

    pub fn span(&self, span: Span) -> Option<[usize; 2]> {
        Some([
            self.0.binary_search(&(span.start() as usize)).ok()?,
            self.0.binary_search(&(span.end() as usize)).ok()?,
        ])
    }
}

pub fn contains(scope: Span, span: Span) -> bool {
    span.start() >= scope.start() && span.end() <= scope.end()
}

pub fn plan(text: &str, limits: ComposeWindowLimits) -> Result<Vec<Span>, ComposeFailure> {
    if text.len().div_ceil(4) <= limits.tokens {
        return Ok(Vec::new());
    }
    let mut windows = Vec::new();
    let mut sentences = sentence_spans(text);
    let Some(first) = sentences.next() else {
        return Ok(windows);
    };
    let mut start = 0;
    let mut end = first.end();
    let mut bytes = end as usize;
    for sentence in sentences {
        let proposed_bytes = bytes + (sentence.end() - end) as usize;
        if proposed_bytes.div_ceil(4) > limits.tokens {
            if windows.len() == limits.max_windows {
                return Err(ComposeFailure::LimitExceeded);
            }
            windows.push(Span::new(start, end).expect("nonempty window"));
            start = sentence.start();
            bytes = (sentence.end() - start) as usize;
        } else {
            bytes = proposed_bytes;
        }
        end = sentence.end();
    }
    if windows.len() == limits.max_windows {
        return Err(ComposeFailure::LimitExceeded);
    }
    windows.push(Span::new(start, end).expect("nonempty window"));
    Ok(windows)
}

#[cfg(test)]
mod tests;
