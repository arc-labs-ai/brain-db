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

/// ASCII bytes counted as one token: the provider-documented rule of thumb
/// that "1 token is approximately 4 characters" for English text (OpenAI,
/// <https://help.openai.com/en/articles/4936856-what-are-tokens-and-how-to-count-them>).
/// It is an average stated by the provider, not a bound: no tokenizer-free
/// rule bounds tokens per byte, so a prompt planned with it can still be
/// refused by the provider as too long.
pub const ASCII_BYTES_PER_TOKEN: usize = 4;

/// Counts one token per [`ASCII_BYTES_PER_TOKEN`] ASCII bytes (rounded up)
/// and one per non-ASCII code point. A non-ASCII code point costs a whole
/// token whatever its script, which over-counts most alphabetic scripts: the
/// estimate errs toward dropping optional context early.
#[must_use]
pub fn estimate_tokens(text: &str) -> usize {
    TokenEstimate::default().including(text).tokens()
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

/// Estimates `ceil(ascii_bytes / ASCII_BYTES_PER_TOKEN)` over the whole window
/// plus one token per non-ASCII code point.
#[derive(Clone, Copy, Default)]
struct TokenEstimate {
    ascii_bytes: usize,
    non_ascii_chars: usize,
}

impl TokenEstimate {
    fn including(mut self, text: &str) -> Self {
        if text.is_ascii() {
            self.ascii_bytes += text.len();
        } else {
            for ch in text.chars() {
                if ch.is_ascii() {
                    self.ascii_bytes += 1;
                } else {
                    self.non_ascii_chars += 1;
                }
            }
        }
        self
    }

    fn tokens(self) -> usize {
        self.ascii_bytes.div_ceil(ASCII_BYTES_PER_TOKEN) + self.non_ascii_chars
    }
}

/// Groups whole sentences within the estimated budget. An oversized sentence stays intact.
pub fn plan(text: &str, limits: ComposeWindowLimits) -> Result<Vec<Span>, ComposeFailure> {
    if estimate_tokens(text) <= limits.tokens {
        return Ok(Vec::new());
    }
    let mut windows = Vec::new();
    let mut sentences = sentence_spans(text);
    let Some(first) = sentences.next() else {
        return Ok(windows);
    };
    let mut start = 0;
    let mut end = first.end();
    let mut estimate = TokenEstimate::default().including(&text[..end as usize]);
    for sentence in sentences {
        let proposed = estimate.including(&text[end as usize..sentence.end() as usize]);
        if proposed.tokens() > limits.tokens {
            if windows.len() == limits.max_windows {
                return Err(ComposeFailure::LimitExceeded);
            }
            windows.push(Span::new(start, end).expect("nonempty window"));
            start = sentence.start();
            estimate =
                TokenEstimate::default().including(&text[start as usize..sentence.end() as usize]);
        } else {
            estimate = proposed;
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
