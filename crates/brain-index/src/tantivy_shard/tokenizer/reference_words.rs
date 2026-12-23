//! The closed classes of words of each supported language that refer without
//! naming: third-person, demonstrative, indefinite and locative pro-forms,
//! the determiners and possessives that open a noun phrase, and the generic
//! kinship nouns a speaker uses for a relative ("my brother", "the kids").
//!
//! Such words pick out a referent only relative to who speaks, what was said
//! before or whose relative it is, so they are never a name: "he", "them",
//! "here" and "my brother" denote someone different in every memory.

use super::person_deixis::PersonDeixis;
use super::{active_lexical_language, resolve_language};

/// One language's closed-class reference forms, each in lower case.
pub struct ReferenceWords {
    /// The ISO 639-1 code of the language, whose person-deictic words open a
    /// noun phrase as possessives ("my", "your") or stand alone ("you").
    code: &'static str,
    /// Pronouns and pro-forms that stand for a referent on their own.
    pro_forms: &'static [&'static str],
    /// Articles, demonstrative and possessive determiners and quantifiers that
    /// open a noun phrase.
    determiners: &'static [&'static str],
    /// Generic kinship nouns, singular and plural.
    kinship: &'static [&'static str],
    /// The determiners among `determiners` that single out a referent the
    /// listener can identify: definite articles, demonstratives and
    /// third-person possessives.
    definite: &'static [&'static str],
}

static ENGLISH: ReferenceWords = ReferenceWords {
    code: "en",
    pro_forms: &[
        "he",
        "him",
        "his",
        "himself",
        "she",
        "her",
        "hers",
        "herself",
        "it",
        "its",
        "itself",
        "they",
        "them",
        "their",
        "theirs",
        "themselves",
        "themself",
        "this",
        "that",
        "these",
        "those",
        "one",
        "ones",
        "someone",
        "somebody",
        "something",
        "anyone",
        "anybody",
        "anything",
        "everyone",
        "everybody",
        "everything",
        "nobody",
        "nothing",
        "none",
        "who",
        "whom",
        "whose",
        "which",
        "what",
        "here",
        "there",
        "each",
        "both",
        "either",
        "neither",
    ],
    determiners: &[
        "the", "a", "an", "this", "that", "these", "those", "his", "her", "its", "their", "some",
        "any", "each", "every", "both", "no", "another", "other", "which", "what", "whose",
    ],
    kinship: &[
        "mother",
        "mothers",
        "mom",
        "moms",
        "mum",
        "mums",
        "mommy",
        "father",
        "fathers",
        "dad",
        "dads",
        "daddy",
        "parent",
        "parents",
        "brother",
        "brothers",
        "sister",
        "sisters",
        "sibling",
        "siblings",
        "son",
        "sons",
        "daughter",
        "daughters",
        "child",
        "children",
        "kid",
        "kids",
        "husband",
        "husbands",
        "wife",
        "wives",
        "spouse",
        "partner",
        "grandmother",
        "grandma",
        "grandfather",
        "grandpa",
        "grandparents",
        "grandson",
        "granddaughter",
        "grandchildren",
        "aunt",
        "aunts",
        "uncle",
        "uncles",
        "cousin",
        "cousins",
        "nephew",
        "nephews",
        "niece",
        "nieces",
    ],
    definite: &[
        "the", "this", "that", "these", "those", "his", "her", "its", "their",
    ],
};

static FRENCH: ReferenceWords = ReferenceWords {
    code: "fr",
    pro_forms: &[
        "il",
        "elle",
        "ils",
        "elles",
        "lui",
        "leur",
        "leurs",
        "eux",
        "le",
        "la",
        "les",
        "se",
        "soi",
        "ce",
        "ceci",
        "cela",
        "ça",
        "celui",
        "celle",
        "ceux",
        "celles",
        "on",
        "quelqu'un",
        "personne",
        "rien",
        "qui",
        "quoi",
        "lequel",
        "laquelle",
        "ici",
        "là",
        "y",
        "en",
    ],
    determiners: &[
        "le", "la", "les", "l'", "un", "une", "des", "du", "de", "ce", "cet", "cette", "ces",
        "son", "sa", "ses", "leur", "leurs", "quel", "quelle", "quels", "quelles", "chaque",
    ],
    kinship: &[
        "mère",
        "maman",
        "père",
        "papa",
        "parents",
        "frère",
        "frères",
        "sœur",
        "sœurs",
        "fils",
        "fille",
        "filles",
        "enfant",
        "enfants",
        "mari",
        "femme",
        "épouse",
        "époux",
        "grand-mère",
        "grand-père",
        "oncle",
        "tante",
        "cousin",
        "cousine",
        "neveu",
        "nièce",
    ],
    definite: &[
        "le", "la", "les", "l'", "ce", "cet", "cette", "ces", "son", "sa", "ses", "leur", "leurs",
    ],
};

static GERMAN: ReferenceWords = ReferenceWords {
    code: "de",
    pro_forms: &[
        "er", "ihn", "ihm", "sie", "ihr", "ihnen", "es", "sich", "dieser", "diese", "dieses",
        "jener", "jene", "jenes", "man", "jemand", "etwas", "niemand", "nichts", "wer", "was",
        "hier", "dort", "da",
    ],
    determiners: &[
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem", "einer",
        "eines", "dieser", "diese", "dieses", "diesen", "diesem", "sein", "seine", "seinen",
        "seinem", "seiner", "ihr", "ihre", "ihren", "ihrem", "ihrer", "jeder", "jede", "jedes",
        "welcher", "welche", "welches",
    ],
    kinship: &[
        "mutter",
        "mama",
        "vater",
        "papa",
        "eltern",
        "bruder",
        "brüder",
        "schwester",
        "schwestern",
        "geschwister",
        "sohn",
        "söhne",
        "tochter",
        "töchter",
        "kind",
        "kinder",
        "mann",
        "ehemann",
        "frau",
        "ehefrau",
        "großmutter",
        "oma",
        "großvater",
        "opa",
        "onkel",
        "tante",
        "cousin",
        "cousine",
        "neffe",
        "nichte",
    ],
    definite: &[
        "der", "die", "das", "den", "dem", "des", "dieser", "diese", "dieses", "diesen", "diesem",
        "sein", "seine", "seinen", "seinem", "seiner", "ihr", "ihre", "ihren", "ihrem", "ihrer",
    ],
};

static SPANISH: ReferenceWords = ReferenceWords {
    code: "es",
    pro_forms: &[
        "él", "ella", "ellos", "ellas", "lo", "la", "los", "las", "le", "les", "se", "sí", "esto",
        "eso", "aquello", "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
        "alguien", "algo", "nadie", "nada", "quién", "qué", "cuál", "aquí", "allí", "ahí",
    ],
    determiners: &[
        "el", "la", "los", "las", "un", "una", "unos", "unas", "este", "esta", "estos", "estas",
        "ese", "esa", "esos", "esas", "su", "sus", "cada", "qué", "cuál",
    ],
    kinship: &[
        "madre", "mamá", "padre", "papá", "padres", "hermano", "hermanos", "hermana", "hermanas",
        "hijo", "hijos", "hija", "hijas", "niño", "niños", "marido", "esposo", "esposa", "mujer",
        "abuela", "abuelo", "abuelos", "tío", "tía", "tíos", "primo", "prima", "sobrino",
        "sobrina",
    ],
    definite: &[
        "el", "la", "los", "las", "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
        "su", "sus",
    ],
};

static ITALIAN: ReferenceWords = ReferenceWords {
    code: "it",
    pro_forms: &[
        "lui", "lei", "loro", "egli", "ella", "esso", "essa", "essi", "esse", "lo", "la", "li",
        "le", "gli", "si", "sé", "questo", "questa", "questi", "queste", "quello", "quella",
        "quelli", "quelle", "qualcuno", "qualcosa", "nessuno", "niente", "nulla", "chi", "cosa",
        "qui", "qua", "lì", "là",
    ],
    determiners: &[
        "il", "lo", "la", "i", "gli", "le", "l'", "un", "uno", "una", "un'", "questo", "questa",
        "questi", "queste", "quel", "quello", "quella", "quei", "quegli", "quelle", "suo", "sua",
        "suoi", "sue", "loro", "ogni", "quale",
    ],
    kinship: &[
        "madre", "mamma", "padre", "papà", "genitori", "fratello", "fratelli", "sorella",
        "sorelle", "figlio", "figli", "figlia", "figlie", "bambino", "bambini", "marito", "moglie",
        "nonna", "nonno", "nonni", "zio", "zia", "zii", "cugino", "cugina", "nipote",
    ],
    definite: &[
        "il", "lo", "la", "i", "gli", "le", "l'", "questo", "questa", "questi", "queste", "quel",
        "quello", "quella", "quei", "quegli", "quelle", "suo", "sua", "suoi", "sue", "loro",
    ],
};

static PORTUGUESE: ReferenceWords = ReferenceWords {
    code: "pt",
    pro_forms: &[
        "ele", "ela", "eles", "elas", "o", "a", "os", "as", "lhe", "lhes", "se", "si", "isto",
        "isso", "aquilo", "este", "esta", "estes", "estas", "esse", "essa", "esses", "essas",
        "alguém", "algo", "ninguém", "nada", "quem", "que", "qual", "aqui", "ali", "lá",
    ],
    determiners: &[
        "o", "a", "os", "as", "um", "uma", "uns", "umas", "este", "esta", "estes", "estas", "esse",
        "essa", "esses", "essas", "seu", "sua", "seus", "suas", "dele", "dela", "cada", "qual",
    ],
    kinship: &[
        "mãe",
        "mamãe",
        "pai",
        "papai",
        "pais",
        "irmão",
        "irmãos",
        "irmã",
        "irmãs",
        "filho",
        "filhos",
        "filha",
        "filhas",
        "criança",
        "crianças",
        "marido",
        "esposo",
        "esposa",
        "mulher",
        "avó",
        "avô",
        "avós",
        "tio",
        "tia",
        "tios",
        "primo",
        "prima",
        "sobrinho",
        "sobrinha",
    ],
    definite: &[
        "o", "a", "os", "as", "este", "esta", "estes", "estas", "esse", "essa", "esses", "essas",
        "seu", "sua", "seus", "suas", "dele", "dela",
    ],
};

static DUTCH: ReferenceWords = ReferenceWords {
    code: "nl",
    pro_forms: &[
        "hij", "hem", "zij", "ze", "haar", "hen", "hun", "het", "zich", "zichzelf", "dit", "dat",
        "deze", "die", "iemand", "iets", "niemand", "niets", "wie", "wat", "hier", "daar", "er",
    ],
    determiners: &[
        "de", "het", "een", "dit", "dat", "deze", "die", "zijn", "haar", "hun", "elk", "elke",
        "welk", "welke",
    ],
    kinship: &[
        "moeder",
        "mama",
        "vader",
        "papa",
        "ouders",
        "broer",
        "broers",
        "zus",
        "zussen",
        "zoon",
        "zonen",
        "dochter",
        "dochters",
        "kind",
        "kinderen",
        "man",
        "echtgenoot",
        "vrouw",
        "echtgenote",
        "oma",
        "opa",
        "grootouders",
        "oom",
        "tante",
        "neef",
        "nicht",
    ],
    definite: &[
        "de", "het", "dit", "dat", "deze", "die", "zijn", "haar", "hun",
    ],
};

/// Each table under its analyzer language name and its ISO 639-1 code.
static TABLES: &[(&str, &str, &ReferenceWords)] = &[
    ("english", "en", &ENGLISH),
    ("french", "fr", &FRENCH),
    ("german", "de", &GERMAN),
    ("spanish", "es", &SPANISH),
    ("italian", "it", &ITALIAN),
    ("portuguese", "pt", &PORTUGUESE),
    ("dutch", "nl", &DUTCH),
];

impl ReferenceWords {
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

    /// Whether `words` open with a determiner that singles out a referent
    /// the listener can identify: a definite article, a demonstrative, or a
    /// possessive ("the turtles", "that game", "my pets", "her plan"); "a
    /// plan", "two turtles", "what game" and "pets" do not.
    #[must_use]
    pub fn opens_definite(&self, words: &str) -> bool {
        let Some(first) = words.split_whitespace().next() else {
            return false;
        };
        self.definite.iter().any(|form| spells_form(first, form))
            || PersonDeixis::for_language(self.code)
                .is_some_and(|deixis| deixis.person(first).is_some())
    }

    /// Whether `words`, as a whole, refer without naming: once the leading
    /// determiners and possessives of the language ("the", "my", "his") are
    /// set aside, nothing is left, or one pro-form or one kinship noun is.
    /// Each word is written in lower case or with only its first letter
    /// capitalised.
    ///
    /// English: "he", "They", "them", "here", "my brother", "the kids" and
    /// "Her" are; "Nate", "IT", "US", "the plan", "my dog" and "Nate's
    /// brother" are not.
    #[must_use]
    pub fn is_reference(&self, words: &str) -> bool {
        let deixis = PersonDeixis::for_language(self.code);
        let words: Vec<&str> = words
            .split_whitespace()
            .map(|word| word.trim_matches(|ch: char| !ch.is_alphanumeric() && ch != '\''))
            .filter(|word| !word.is_empty())
            .collect();
        if words.is_empty() {
            return false;
        }
        let opens = |word: &str| {
            self.determiners.iter().any(|form| spells_form(word, form))
                || deixis.is_some_and(|deixis| deixis.person(word).is_some())
        };
        let rest = words.iter().position(|word| !opens(word));
        let Some(rest) = rest else {
            return true;
        };
        let [head] = &words[rest..] else {
            return false;
        };
        self.pro_forms
            .iter()
            .chain(self.kinship)
            .any(|form| spells_form(head, form))
            || deixis.is_some_and(|deixis| deixis.person(head).is_some())
    }
}

/// Whether `word` spells the lower-case `form`, allowing a capital first
/// letter and either apostrophe.
fn spells_form(word: &str, form: &str) -> bool {
    let mut written = word.chars().map(|c| if c == '\u{2019}' { '\'' } else { c });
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

    fn english() -> &'static ReferenceWords {
        ReferenceWords::for_language("en").unwrap()
    }

    #[test]
    fn pronouns_pro_forms_and_kinship_descriptions_refer_without_naming() {
        let words = english();
        for spelled in [
            "he",
            "He",
            "They",
            "them",
            "here",
            "that",
            "my brother",
            "My brother",
            "his sister",
            "the kids",
            "you",
            "the",
        ] {
            assert!(words.is_reference(spelled), "{spelled}");
        }
    }

    #[test]
    fn names_acronyms_and_common_nouns_are_not_reference_words() {
        let words = english();
        for spelled in [
            "Nate",
            "Joanna",
            "IT",
            "US",
            "HE",
            "the plan",
            "my dog",
            "Nate's brother",
            "brother Ali",
            "Catan",
            "",
        ] {
            assert!(!words.is_reference(spelled), "{spelled}");
        }
    }

    #[test]
    fn a_definite_demonstrative_or_possessive_opening_singles_a_referent_out() {
        let words = english();
        for spelled in [
            "the turtles",
            "That game",
            "my pets",
            "her plan",
            "your dog",
        ] {
            assert!(words.opens_definite(spelled), "{spelled}");
        }
        for spelled in ["a plan", "two turtles", "what game", "pets", "Catan", ""] {
            assert!(!words.opens_definite(spelled), "{spelled}");
        }
        let french = ReferenceWords::for_language("fr").unwrap();
        assert!(french.opens_definite("la tortue"));
        assert!(!french.opens_definite("une tortue"));
    }

    #[test]
    fn each_language_reads_its_own_pronouns_and_kinship_nouns() {
        let french = ReferenceWords::for_language("fr-FR").unwrap();
        assert!(french.is_reference("Elle"));
        assert!(french.is_reference("mon frère"));
        let german = ReferenceWords::for_language("de").unwrap();
        assert!(german.is_reference("Sie"));
        assert!(german.is_reference("meine Schwester"));
        assert!(!german.is_reference("Berlin"));
        let spanish = ReferenceWords::for_language("spanish").unwrap();
        assert!(spanish.is_reference("su hermana"));
        assert!(ReferenceWords::for_language("japanese").is_none());
    }
}
