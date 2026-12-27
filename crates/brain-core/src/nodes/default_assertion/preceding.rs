//! The turns a memory's session held just before it, offered to the
//! memory's composition as context for its references.
//!
//! A turn of a conversation often refers back to something an earlier turn
//! named: "I've kept them for 3 years" says nothing on its own about what
//! "them" is. Before composing a memory that belongs to a session, the owner
//! reads the most recent earlier memories of that session and offers their
//! words, oldest first, so the composer can give a reference the name of what
//! it refers to. They are context only: every fact still quotes the memory
//! itself, and a name taken from them must be spelled there.
//!
//! - Chat session, earlier turn "I just got two ferrets!"; this turn "I've kept
//!   them for 3 years" → the role quoting "them" is named `ferrets`.
//! - Support thread, earlier message "The router on floor 3 keeps rebooting";
//!   this message "It came back after the firmware update" → "It" is the
//!   router.

/// One earlier turn of the memory's session: who said it, when the source
/// names them, and its words.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrecedingTurn {
    speaker: Option<Box<str>>,
    text: Box<str>,
}

impl PrecedingTurn {
    /// Longest text kept of one turn, in bytes; a longer turn keeps its end,
    /// cut at a character boundary, since its last words are what the next
    /// turn refers back to.
    pub const MAX_TEXT_BYTES: usize = 1024;

    /// The turn `text` said by `speaker`; `None` when the text is blank.
    #[must_use]
    pub fn new(speaker: Option<&str>, text: &str) -> Option<Self> {
        let text = text.trim();
        if text.is_empty() {
            return None;
        }
        let mut start = text.len().saturating_sub(Self::MAX_TEXT_BYTES);
        while !text.is_char_boundary(start) {
            start += 1;
        }
        Some(Self {
            speaker: speaker
                .map(str::trim)
                .filter(|speaker| !speaker.is_empty())
                .map(Into::into),
            text: text[start..].into(),
        })
    }

    /// Who said the turn, when its source names them.
    #[must_use]
    pub fn speaker(&self) -> Option<&str> {
        self.speaker.as_deref()
    }

    /// The turn's words.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// The earlier turns offered to one memory's composition, oldest first.
/// Bounded by [`PrecedingTurns::MAX`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PrecedingTurns(Vec<PrecedingTurn>);

static NONE: PrecedingTurns = PrecedingTurns(Vec::new());

impl PrecedingTurns {
    /// Most earlier turns offered to one memory.
    pub const MAX: usize = 6;

    /// The last [`Self::MAX`] of `turns`, given oldest first.
    #[must_use]
    pub fn new(turns: impl IntoIterator<Item = PrecedingTurn>) -> Self {
        let mut turns: Vec<_> = turns.into_iter().collect();
        let excess = turns.len().saturating_sub(Self::MAX);
        turns.drain(..excess);
        Self(turns)
    }

    /// No earlier turns.
    #[must_use]
    pub fn none() -> &'static Self {
        &NONE
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The turns, oldest first.
    #[must_use]
    pub fn as_slice(&self) -> &[PrecedingTurn] {
        &self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_turn_keeps_its_last_words_at_a_character_boundary() {
        let text = format!("{}é the ferrets", "a".repeat(PrecedingTurn::MAX_TEXT_BYTES));
        let turn = PrecedingTurn::new(Some("Velk"), &text).unwrap();
        assert!(turn.text().len() <= PrecedingTurn::MAX_TEXT_BYTES);
        assert!(turn.text().ends_with("é the ferrets"));
        assert_eq!(turn.speaker(), Some("Velk"));
    }

    #[test]
    fn a_blank_turn_is_not_offered_and_a_blank_speaker_is_unnamed() {
        assert!(PrecedingTurn::new(Some("Velk"), "  ").is_none());
        assert_eq!(PrecedingTurn::new(Some(" "), "hi").unwrap().speaker(), None);
    }

    #[test]
    fn only_the_most_recent_turns_are_offered_oldest_first() {
        let turns = PrecedingTurns::new(
            (0..PrecedingTurns::MAX + 2)
                .map(|index| PrecedingTurn::new(None, &format!("turn {index}")).unwrap()),
        );
        let texts: Vec<_> = turns.as_slice().iter().map(PrecedingTurn::text).collect();
        assert_eq!(texts.len(), PrecedingTurns::MAX);
        assert_eq!(texts.first(), Some(&"turn 2"));
        assert_eq!(texts.last(), Some(&"turn 7"));
    }
}
