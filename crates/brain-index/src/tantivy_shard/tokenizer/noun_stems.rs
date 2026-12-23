//! The stems of a short noun phrase in a given language, so two spellings of
//! one noun ("pets" and "pet", "notebooks" and "notebook") compare equal the
//! way the lexical index folds them.

use tantivy::tokenizer::{TokenStream, Tokenizer};

use super::BrainTokenizer;

/// ISO 639-1 codes of the analyzer's stemming languages.
const CODES: &[(&str, &str)] = &[
    ("ar", "arabic"),
    ("da", "danish"),
    ("nl", "dutch"),
    ("en", "english"),
    ("fi", "finnish"),
    ("fr", "french"),
    ("de", "german"),
    ("el", "greek"),
    ("hu", "hungarian"),
    ("it", "italian"),
    ("no", "norwegian"),
    ("nb", "norwegian"),
    ("pt", "portuguese"),
    ("ro", "romanian"),
    ("ru", "russian"),
    ("es", "spanish"),
    ("sv", "swedish"),
    ("ta", "tamil"),
    ("tr", "turkish"),
];

/// The lowercased, stemmed words of `text` under `language` — an analyzer
/// language name ("english") or a BCP 47 tag ("en", "pt-BR") — or under the
/// process's lexical language when `language` is `None`. A language without
/// a stemmer keeps each word's lowercased surface.
///
/// English: "Pets" → `["pet"]`, "ice cream" → `["ice", "cream"]`.
#[must_use]
pub fn noun_stems(language: Option<&str>, text: &str) -> Vec<String> {
    let mut tokenizer = match language {
        Some(language) => {
            let primary = language
                .trim()
                .split(['-', '_'])
                .next()
                .unwrap_or_default()
                .to_ascii_lowercase();
            let name = CODES
                .iter()
                .find(|(code, _)| *code == primary)
                .map_or(language, |(_, name)| name);
            BrainTokenizer::for_language(name)
        }
        None => BrainTokenizer::new(),
    };
    let mut stream = tokenizer.token_stream(text);
    let mut stems = Vec::new();
    while stream.advance() {
        stems.push(stream.token().text.clone());
    }
    stems
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plural_and_its_singular_share_their_stems_in_the_memory_language() {
        assert_eq!(
            noun_stems(Some("en"), "Pets"),
            noun_stems(Some("en"), "pet")
        );
        assert_eq!(
            noun_stems(Some("english"), "notebooks"),
            noun_stems(Some("english"), "notebook")
        );
        assert_ne!(
            noun_stems(Some("en"), "Catan"),
            noun_stems(Some("en"), "game")
        );
        assert_eq!(
            noun_stems(Some("de-DE"), "Spiele"),
            noun_stems(Some("de"), "Spiele")
        );
    }

    #[test]
    fn a_language_without_a_stemmer_compares_lowercased_words() {
        assert_eq!(noun_stems(Some("none"), "Pets"), ["pets"]);
        assert_ne!(
            noun_stems(Some("ja"), "pets"),
            noun_stems(Some("ja"), "pet")
        );
    }
}
