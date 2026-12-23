use std::ops::Range;

use gliner_rs::{model::BoundaryModel, Schema};

use super::inference_failure;
use crate::protocol::Failure;

use brain_core::extraction_worker::{window_overlap_words, WINDOW_TOKENS as MAX_TOKENS};

const MAX_INPUT_BYTES: usize = 64 * 1024;
const MAX_WINDOW_BYTES: usize = 4096;

pub struct Planner<'a>(&'a BoundaryModel);

impl<'a> Planner<'a> {
    pub fn new(model: &'a BoundaryModel) -> Self {
        Self(model)
    }

    pub fn prompt_width(&self, labels: &[&str]) -> Result<usize, Failure> {
        let mut width = 0;
        for count in 1..=labels.len() {
            let schema = Schema::new().entities(labels[..count].iter().copied());
            if self.encoded_len("", &schema)? > MAX_TOKENS - 32 {
                break;
            }
            width = count;
        }
        if width == 0 {
            return Err(Failure::bad_request("label leaves no room for text"));
        }
        Ok(width)
    }

    fn encoded_len(&self, text: &str, schema: &Schema) -> Result<usize, Failure> {
        self.0
            .processor()
            .prepare(text, schema, None)
            .map(|prepared| prepared.input_ids.len())
            .map_err(|_| inference_failure("tokenization"))
    }

    pub fn visit_windows(
        &self,
        text: &str,
        schema: &Schema,
        mut visit: impl FnMut(Range<usize>, usize) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        if text.trim().is_empty() {
            return Ok(());
        }
        if text.len() <= MAX_WINDOW_BYTES {
            let tokens = self.encoded_len(text, schema)?;
            if tokens <= MAX_TOKENS {
                return visit(0..text.len(), tokens);
            }
        }
        let words = self.0.word_splitter().split(text, false);
        let mut next = 0;
        while next < words.len() {
            let start = words[next].byte_start;
            let available = &words[next..words.len().min(next + MAX_TOKENS)];
            let mut count =
                available.partition_point(|word| word.byte_end - start <= MAX_WINDOW_BYTES);
            while count > 0 {
                let end = available[count - 1].byte_end;
                let tokens = self.encoded_len(&text[start..end], schema)?;
                if tokens <= MAX_TOKENS {
                    visit(start..end, tokens)?;
                    break;
                }
                count /= 2;
            }
            if count == 0 {
                self.visit_word_pieces(text, start..words[next].byte_end, schema, &mut visit)?;
                next += 1;
            } else if next + count == words.len() {
                break;
            } else {
                next += count - window_overlap_words(count);
            }
        }
        Ok(())
    }

    fn visit_word_pieces(
        &self,
        text: &str,
        word: Range<usize>,
        schema: &Schema,
        visit: &mut impl FnMut(Range<usize>, usize) -> Result<(), Failure>,
    ) -> Result<(), Failure> {
        let mut start = word.start;
        while start < word.end {
            let scalar_end = text.ceil_char_boundary(start + 1);
            let mut end = text.floor_char_boundary(word.end.min(start + MAX_WINDOW_BYTES));
            loop {
                let tokens = self.encoded_len(&text[start..end], schema)?;
                if tokens <= MAX_TOKENS {
                    visit(start..end, tokens)?;
                    start = end;
                    break;
                }
                if end == scalar_end {
                    return Err(Failure::bad_request("text cannot fit the encoder context"));
                }
                end = text.floor_char_boundary(scalar_end.max(start + (end - start) / 2));
            }
        }
        Ok(())
    }
}

pub fn classifier_prefix(text: &str) -> &str {
    if text.len() <= MAX_INPUT_BYTES {
        return text;
    }
    let end = text.floor_char_boundary(MAX_INPUT_BYTES);
    let prefix = &text[..end];
    if text[end..].starts_with(char::is_whitespace) {
        prefix
    } else {
        &prefix[..prefix.rfind(char::is_whitespace).unwrap_or(end)]
    }
}
