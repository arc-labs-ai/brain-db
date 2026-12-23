//! The closed class of person-deictic words of each supported language: the
//! personal pronouns and possessive determiners whose referent is fixed by
//! who speaks and who is spoken to, never by the words around them.
//!
//! A language's table lists only forms that are deictic in every use. A form
//! that is also a third-person pronoun or another word ("ihr" and "Sie" in
//! German, "ci" and "vi" in Italian, "seu" in Portuguese) is left out, so its
//! words are never decided by this table.

use super::{active_lexical_language, resolve_language};

/// The grammatical person a deictic word denotes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GrammaticalPerson {
    /// The speaker alone: "I", "my", "je", "mein".
    FirstSingular,
    /// The speaker with others: "we", "our", "nous", "unser".
    FirstPlural,
    /// The one or ones spoken to: "you", "your", "tu", "dein".
    Second,
}

/// One language's person-deictic forms, each in lower case.
pub struct PersonDeixis {
    forms: &'static [(&'static str, GrammaticalPerson)],
}

use GrammaticalPerson::{FirstPlural as P1, FirstSingular as S1, Second as S2};

static ENGLISH: PersonDeixis = PersonDeixis {
    forms: &[
        ("i", S1),
        ("me", S1),
        ("my", S1),
        ("mine", S1),
        ("myself", S1),
        ("we", P1),
        ("us", P1),
        ("our", P1),
        ("ours", P1),
        ("ourselves", P1),
        ("you", S2),
        ("your", S2),
        ("yours", S2),
        ("yourself", S2),
        ("yourselves", S2),
    ],
};

static FRENCH: PersonDeixis = PersonDeixis {
    forms: &[
        ("je", S1),
        ("j'", S1),
        ("me", S1),
        ("m'", S1),
        ("moi", S1),
        ("mon", S1),
        ("ma", S1),
        ("mes", S1),
        ("nous", P1),
        ("notre", P1),
        ("nos", P1),
        ("tu", S2),
        ("te", S2),
        ("t'", S2),
        ("toi", S2),
        ("ton", S2),
        ("ta", S2),
        ("tes", S2),
        ("vous", S2),
        ("votre", S2),
        ("vos", S2),
    ],
};

static GERMAN: PersonDeixis = PersonDeixis {
    forms: &[
        ("ich", S1),
        ("mich", S1),
        ("mir", S1),
        ("mein", S1),
        ("meine", S1),
        ("meinen", S1),
        ("meinem", S1),
        ("meiner", S1),
        ("meines", S1),
        ("wir", P1),
        ("uns", P1),
        ("unser", P1),
        ("unsere", P1),
        ("unseren", P1),
        ("unserem", P1),
        ("unserer", P1),
        ("unseres", P1),
        ("du", S2),
        ("dich", S2),
        ("dir", S2),
        ("dein", S2),
        ("deine", S2),
        ("deinen", S2),
        ("deinem", S2),
        ("deiner", S2),
        ("deines", S2),
        ("euch", S2),
        ("euer", S2),
        ("eure", S2),
        ("euren", S2),
        ("eurem", S2),
        ("eurer", S2),
        ("eures", S2),
    ],
};

static SPANISH: PersonDeixis = PersonDeixis {
    forms: &[
        ("yo", S1),
        ("me", S1),
        ("mí", S1),
        ("mi", S1),
        ("mis", S1),
        ("conmigo", S1),
        ("mío", S1),
        ("mía", S1),
        ("míos", S1),
        ("mías", S1),
        ("nosotros", P1),
        ("nosotras", P1),
        ("nos", P1),
        ("nuestro", P1),
        ("nuestra", P1),
        ("nuestros", P1),
        ("nuestras", P1),
        ("tú", S2),
        ("tu", S2),
        ("tus", S2),
        ("te", S2),
        ("ti", S2),
        ("contigo", S2),
        ("tuyo", S2),
        ("tuya", S2),
        ("tuyos", S2),
        ("tuyas", S2),
        ("usted", S2),
        ("ustedes", S2),
        ("vosotros", S2),
        ("vosotras", S2),
        ("os", S2),
        ("vuestro", S2),
        ("vuestra", S2),
        ("vuestros", S2),
        ("vuestras", S2),
    ],
};

static ITALIAN: PersonDeixis = PersonDeixis {
    forms: &[
        ("io", S1),
        ("me", S1),
        ("mi", S1),
        ("mio", S1),
        ("mia", S1),
        ("miei", S1),
        ("mie", S1),
        ("noi", P1),
        ("nostro", P1),
        ("nostra", P1),
        ("nostri", P1),
        ("nostre", P1),
        ("tu", S2),
        ("te", S2),
        ("ti", S2),
        ("tuo", S2),
        ("tua", S2),
        ("tuoi", S2),
        ("tue", S2),
        ("voi", S2),
        ("vostro", S2),
        ("vostra", S2),
        ("vostri", S2),
        ("vostre", S2),
    ],
};

static PORTUGUESE: PersonDeixis = PersonDeixis {
    forms: &[
        ("eu", S1),
        ("me", S1),
        ("mim", S1),
        ("meu", S1),
        ("minha", S1),
        ("meus", S1),
        ("minhas", S1),
        ("comigo", S1),
        ("nós", P1),
        ("nos", P1),
        ("nosso", P1),
        ("nossa", P1),
        ("nossos", P1),
        ("nossas", P1),
        ("conosco", P1),
        ("tu", S2),
        ("te", S2),
        ("ti", S2),
        ("teu", S2),
        ("tua", S2),
        ("teus", S2),
        ("tuas", S2),
        ("contigo", S2),
        ("você", S2),
        ("vocês", S2),
        ("vós", S2),
        ("vosso", S2),
        ("vossa", S2),
        ("vossos", S2),
        ("vossas", S2),
    ],
};

static DUTCH: PersonDeixis = PersonDeixis {
    forms: &[
        ("ik", S1),
        ("mij", S1),
        ("me", S1),
        ("mijn", S1),
        ("wij", P1),
        ("we", P1),
        ("ons", P1),
        ("onze", P1),
        ("jij", S2),
        ("je", S2),
        ("jou", S2),
        ("jouw", S2),
        ("jullie", S2),
        ("u", S2),
        ("uw", S2),
    ],
};

/// Each table under its analyzer language name and its ISO 639-1 code.
static TABLES: &[(&str, &str, &PersonDeixis)] = &[
    ("english", "en", &ENGLISH),
    ("french", "fr", &FRENCH),
    ("german", "de", &GERMAN),
    ("spanish", "es", &SPANISH),
    ("italian", "it", &ITALIAN),
    ("portuguese", "pt", &PORTUGUESE),
    ("dutch", "nl", &DUTCH),
];

impl PersonDeixis {
    /// The table of `language`, an analyzer language name ("english") or a
    /// BCP 47 tag ("en", "pt-BR"); `None` for a language with no table.
    #[must_use]
    pub fn for_language(language: &str) -> Option<&'static Self> {
        let canonical = resolve_language(language).0;
        let primary = language
            .trim()
            .split(['-', '_'])
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        TABLES
            .iter()
            .find(|(name, code, _)| *name == canonical || *code == primary)
            .map(|(_, _, table)| *table)
    }

    /// The table of the process's lexical language, when it has one.
    #[must_use]
    pub fn active() -> Option<&'static Self> {
        Self::for_language(active_lexical_language())
    }

    /// The person `words` denote when they are, as a whole, one deictic form
    /// of this language, written in lower case or with its first letter
    /// capitalised: "I", "my", "You" and "i" are; "US", "my dog" and "Nate"
    /// are not. A typographic apostrophe reads as a straight one ("J’").
    #[must_use]
    pub fn person(&self, words: &str) -> Option<GrammaticalPerson> {
        let words = words.trim();
        self.forms
            .iter()
            .find(|(form, _)| spells_form(words, form))
            .map(|(_, person)| *person)
    }
}

/// Whether `words` spell the lower-case `form`, allowing a capital first
/// letter and either apostrophe.
fn spells_form(words: &str, form: &str) -> bool {
    let mut written = words
        .chars()
        .map(|c| if c == '\u{2019}' { '\'' } else { c });
    let mut expected = form.chars();
    match (written.next(), expected.next()) {
        (Some(first), Some(lower)) if first == lower || first.to_lowercase().eq([lower]) => {}
        _ => return false,
    }
    written.eq(expected)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_and_second_person_words_are_read_by_person_in_each_language() {
        let english = PersonDeixis::for_language("english").unwrap();
        for (words, person) in [
            ("I", S1),
            ("i", S1),
            ("my", S1),
            ("My", S1),
            ("we", P1),
            ("our", P1),
            ("you", S2),
            ("Your", S2),
        ] {
            assert_eq!(english.person(words), Some(person), "{words}");
        }
        let french = PersonDeixis::for_language("fr-FR").unwrap();
        assert_eq!(french.person("J’"), Some(S1));
        assert_eq!(french.person("vous"), Some(S2));
        let german = PersonDeixis::for_language("de").unwrap();
        assert_eq!(german.person("Ich"), Some(S1));
        assert_eq!(german.person("dein"), Some(S2));
    }

    #[test]
    fn names_phrases_acronyms_and_ambiguous_pronouns_are_not_deictic() {
        let english = PersonDeixis::for_language("en").unwrap();
        for words in ["US", "ME", "my dog", "Nate", "they", "his", ""] {
            assert_eq!(english.person(words), None, "{words}");
        }
        let german = PersonDeixis::for_language("german").unwrap();
        for words in ["Sie", "ihr", "Ihr"] {
            assert_eq!(german.person(words), None, "{words}");
        }
    }

    #[test]
    fn a_language_without_a_table_reads_no_words_as_deictic() {
        assert!(PersonDeixis::for_language("japanese").is_none());
        assert!(PersonDeixis::for_language("none").is_none());
    }
}
