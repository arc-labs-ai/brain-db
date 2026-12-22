//! Questions a memory answers, proposed by the same compose call that
//! proposes its assertions. Recall matches a cue against them (HyPE).
//!
//! The same call proposes contrast questions: questions on subjects the
//! memory does not mention, which it therefore does not answer. They are
//! never searched; recall measures how far a question the memory answers
//! lies from them, so a space judges relevance from its first memory.

use thiserror::Error;

use crate::time::Span;

/// Questions one memory may carry.
pub const MAX_ANSWERED_QUESTIONS: usize = 5;
/// Contrast questions one memory may carry.
pub const MAX_CONTRAST_QUESTIONS: usize = 5;
/// Bytes of one question's text.
pub const MAX_QUESTION_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum AnsweredQuestionError {
    /// The text is not a non-empty question of at most [`MAX_QUESTION_BYTES`]
    /// ending in `?`.
    #[error("a question is 2..=256 bytes ending in '?'")]
    Text,
    /// More than [`MAX_ANSWERED_QUESTIONS`] distinct questions.
    #[error("a memory carries at most {MAX_ANSWERED_QUESTIONS} questions")]
    Limit,
}

/// One question the memory answers and the source bytes that answer it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnsweredQuestion {
    text: Box<str>,
    answer: Span,
}

impl AnsweredQuestion {
    /// Trims the text; refuses a text that is not a bounded question.
    pub fn new(text: &str, answer: Span) -> Result<Self, AnsweredQuestionError> {
        Ok(Self {
            text: question_text(text)?.into(),
            answer,
        })
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[must_use]
    pub const fn answer(&self) -> Span {
        self.answer
    }
}

/// At most [`MAX_ANSWERED_QUESTIONS`] questions with distinct texts, in
/// proposal order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AnsweredQuestions(Vec<AnsweredQuestion>);

impl AnsweredQuestions {
    pub fn new(questions: Vec<AnsweredQuestion>) -> Result<Self, AnsweredQuestionError> {
        let mut set = Self::default();
        for question in questions {
            if !set.offer(question) && set.is_full() {
                return Err(AnsweredQuestionError::Limit);
            }
        }
        Ok(set)
    }

    /// Keeps a question whose text is new while room remains; reports whether
    /// it was kept.
    pub fn offer(&mut self, question: AnsweredQuestion) -> bool {
        if self.is_full() || self.0.iter().any(|kept| kept.text == question.text) {
            return false;
        }
        self.0.push(question);
        true
    }

    #[must_use]
    pub fn is_full(&self) -> bool {
        self.0.len() == MAX_ANSWERED_QUESTIONS
    }

    #[must_use]
    pub fn as_slice(&self) -> &[AnsweredQuestion] {
        &self.0
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

/// The trimmed text of a bounded question.
fn question_text(text: &str) -> Result<&str, AnsweredQuestionError> {
    let text = text.trim();
    if text.len() <= 1 || text.len() > MAX_QUESTION_BYTES || !text.ends_with('?') {
        return Err(AnsweredQuestionError::Text);
    }
    Ok(text)
}

/// At most [`MAX_CONTRAST_QUESTIONS`] distinct bounded questions on subjects
/// the memory does not mention, in proposal order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContrastQuestions(Vec<Box<str>>);

impl ContrastQuestions {
    /// Keeps a bounded question whose trimmed text is new while room remains;
    /// reports whether it was kept.
    pub fn offer(&mut self, text: &str) -> bool {
        let Ok(text) = question_text(text) else {
            return false;
        };
        if self.is_full() || self.0.iter().any(|kept| **kept == *text) {
            return false;
        }
        self.0.push(text.into());
        true
    }

    #[must_use]
    pub fn is_full(&self) -> bool {
        self.0.len() == MAX_CONTRAST_QUESTIONS
    }

    #[must_use]
    pub fn as_slice(&self) -> &[Box<str>] {
        &self.0
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u32, end: u32) -> Span {
        Span::new(start, end).unwrap()
    }

    #[test]
    fn a_question_is_a_bounded_text_ending_in_a_question_mark() {
        assert_eq!(
            AnsweredQuestion::new(" Where did Ana move? ", span(0, 4))
                .unwrap()
                .text(),
            "Where did Ana move?"
        );
        for text in ["", "?", "Ana moved.", &format!("{}?", "a".repeat(256))] {
            assert_eq!(
                AnsweredQuestion::new(text, span(0, 4)),
                Err(AnsweredQuestionError::Text)
            );
        }
    }

    #[test]
    fn a_memory_keeps_at_most_five_distinct_questions() {
        let question = |text: &str| AnsweredQuestion::new(text, span(0, 1)).unwrap();
        let texts = ["Who?", "What?", "When?", "Where?", "Why?"];
        let mut set = AnsweredQuestions::default();
        assert!(set.offer(question("Who?")));
        assert!(!set.offer(question("Who?")));
        for text in &texts[1..] {
            assert!(set.offer(question(text)));
        }
        assert!(set.is_full());
        assert!(!set.offer(question("How?")));
        assert_eq!(set.len(), MAX_ANSWERED_QUESTIONS);
        let kept: Vec<&str> = set.as_slice().iter().map(AnsweredQuestion::text).collect();
        assert_eq!(kept, texts);
    }

    #[test]
    fn five_proposed_questions_decode_and_a_sixth_is_refused() {
        let question = |text: &str| AnsweredQuestion::new(text, span(0, 1)).unwrap();
        let five = ["Who?", "What?", "When?", "Where?", "Why?"].map(question);
        assert_eq!(
            AnsweredQuestions::new(five.to_vec()).map(|set| set.len()),
            Ok(5)
        );
        let mut six = five.to_vec();
        six.push(question("How?"));
        assert_eq!(
            AnsweredQuestions::new(six),
            Err(AnsweredQuestionError::Limit)
        );
    }

    #[test]
    fn a_memory_keeps_at_most_five_distinct_bounded_contrast_questions() {
        let mut set = ContrastQuestions::default();
        assert!(set.offer(" What is the capital of Peru? "));
        assert!(!set.offer("What is the capital of Peru?"));
        assert!(!set.offer("Not a question."));
        for text in [
            "How tall is Everest?",
            "Who wrote Hamlet?",
            "When did Rome fall?",
            "Where is Timbuktu?",
        ] {
            assert!(set.offer(text));
        }
        assert!(!set.offer("Why is the sky blue?"));
        assert_eq!(set.len(), MAX_CONTRAST_QUESTIONS);
        assert_eq!(&*set.as_slice()[0], "What is the capital of Peru?");
    }
}
