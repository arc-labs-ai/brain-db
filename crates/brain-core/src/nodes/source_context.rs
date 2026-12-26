use std::str::Split;

use serde::{Deserialize, Serialize};
use smallvec::SmallVec;
use thiserror::Error;

const MAX_IDENTIFIER_BYTES: usize = 256;

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SourceContextError {
    #[error("locale must be a well-formed BCP-47 tag of at most {MAX_IDENTIFIER_BYTES} bytes")]
    InvalidLocale,
    #[error("{field} must be nonblank, contain no control characters, and fit in {MAX_IDENTIFIER_BYTES} bytes")]
    InvalidIdentifier { field: &'static str },
}

/// A supplied participant name. The active schema determines any entity binding.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub struct SourceIdentity(String);

impl SourceIdentity {
    pub fn new(name: String) -> Result<Self, SourceContextError> {
        check_identifier("source identity name", &name)?;
        Ok(Self(name))
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.0
    }

    /// The exact-match form every creator index files and every lookup probes.
    #[must_use]
    pub fn lookup_name(&self) -> String {
        normalize_speaker_name(&self.0)
    }
}

/// Maximum UTF-8 length of an indexed creator name.
pub const MAX_SPEAKER_BYTES: usize = 256;

/// The exact-match form of a creator name: its folded spelling. Writers and
/// readers of creator postings both use it, so a name matches under any case,
/// composition or spacing; the words of the name are kept as written.
#[must_use]
pub fn normalize_speaker_name(name: &str) -> String {
    fold_speaker_text(name)
}

/// Unicode NFC, lower case and single spaces: the fold applied to creator
/// names and to the cue words probed against them.
#[must_use]
pub fn fold_speaker_text(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;

    text.nfc()
        .collect::<String>()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

impl TryFrom<String> for SourceIdentity {
    type Error = SourceContextError;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        Self::new(name)
    }
}

fn check_identifier(field: &'static str, value: &str) -> Result<(), SourceContextError> {
    if value.len() > MAX_IDENTIFIER_BYTES
        || value.trim().is_empty()
        || value.chars().any(char::is_control)
    {
        return Err(SourceContextError::InvalidIdentifier { field });
    }
    Ok(())
}

/// A well-formed BCP-47 tag with any explicitly supplied region.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Locale {
    tag: String,
    region: Option<(u8, u8)>,
}

impl Locale {
    pub fn new(tag: String) -> Result<Self, SourceContextError> {
        if tag.len() > MAX_IDENTIFIER_BYTES {
            return Err(SourceContextError::InvalidLocale);
        }
        let region = parse_locale_region(&tag)?;
        Ok(Self { tag, region })
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.tag
    }

    /// The case-insensitive region subtag. Extension and private-use subtags supply no region.
    #[must_use]
    pub fn region(&self) -> Option<&str> {
        let (start, len) = self.region?;
        let start = usize::from(start);
        Some(&self.tag[start..start + usize::from(len)])
    }
}

impl TryFrom<String> for Locale {
    type Error = SourceContextError;

    fn try_from(tag: String) -> Result<Self, Self::Error> {
        Self::new(tag)
    }
}

fn parse_locale_region(tag: &str) -> Result<Option<(u8, u8)>, SourceContextError> {
    use SourceContextError::InvalidLocale;

    let mut subtags = tag.split('-').peekable();
    if subtags
        .next_if(|part| part.eq_ignore_ascii_case("x")) // protocol-token: BCP 47 private-use subtag
        .is_some()
    {
        check_private_use(subtags)?;
        return Ok(None);
    }

    // These irregular BCP-47 tags are whole registered tags.
    if tag.eq_ignore_ascii_case("en-GB-oed") {
        return Ok(Some((3, 2)));
    }
    const IRREGULAR_TAGS_WITHOUT_REGION: &[&str] = &[
        "i-ami",
        "i-bnn",
        "i-default",
        "i-enochian",
        "i-hak",
        "i-klingon",
        "i-lux",
        "i-mingo",
        "i-navajo",
        "i-pwn",
        "i-tao",
        "i-tay",
        "i-tsu",
        "sgn-BE-FR",
        "sgn-BE-NL",
        "sgn-CH-DE",
    ];
    if IRREGULAR_TAGS_WITHOUT_REGION
        .iter()
        .any(|part| tag.eq_ignore_ascii_case(part))
    {
        return Ok(None);
    }

    let language = subtags.next().ok_or(InvalidLocale)?;
    if !alphabetic(language, 2, 8) {
        return Err(InvalidLocale);
    }
    let mut offset = language.len() + 1;
    if language.len() <= 3 {
        for _ in 0..3 {
            let Some(extlang) = subtags.next_if(|part| alphabetic(part, 3, 3)) else {
                break;
            };
            offset += extlang.len() + 1;
        }
    }
    if let Some(script) = subtags.next_if(|part| alphabetic(part, 4, 4)) {
        offset += script.len() + 1;
    }
    let region = match subtags.next_if(|part| {
        alphabetic(part, 2, 2) || (part.len() == 3 && part.bytes().all(|b| b.is_ascii_digit()))
    }) {
        Some(part) => Some((
            u8::try_from(offset).map_err(|_| InvalidLocale)?,
            u8::try_from(part.len()).map_err(|_| InvalidLocale)?,
        )),
        None => None,
    };
    check_locale_suffix(subtags)?;
    Ok(region)
}

fn check_locale_suffix(
    mut subtags: std::iter::Peekable<Split<'_, char>>,
) -> Result<(), SourceContextError> {
    use SourceContextError::InvalidLocale;

    let mut variants = SmallVec::<[&str; 8]>::new();
    while let Some(variant) = subtags.next_if(|part| {
        alphanumeric(part, 5, 8)
            || (alphanumeric(part, 4, 4) && part.as_bytes()[0].is_ascii_digit())
    }) {
        if variants
            .iter()
            .any(|prev| variant.eq_ignore_ascii_case(prev))
        {
            return Err(InvalidLocale);
        }
        variants.push(variant);
    }

    let mut extensions = 0_u64;
    while let Some(part) = subtags.next() {
        // protocol-token: BCP 47 private-use subtag
        if part.eq_ignore_ascii_case("x") {
            return check_private_use(subtags);
        }
        if !alphanumeric(part, 1, 1) {
            return Err(InvalidLocale);
        }
        let singleton = part.as_bytes()[0].to_ascii_lowercase();
        let index = if singleton.is_ascii_digit() {
            singleton - b'0'
        } else {
            singleton - b'a' + 10
        };
        let bit = 1 << index;
        if extensions & bit != 0 || subtags.next_if(|value| alphanumeric(value, 2, 8)).is_none() {
            return Err(InvalidLocale);
        }
        extensions |= bit;
        while subtags.next_if(|value| alphanumeric(value, 2, 8)).is_some() {}
    }
    Ok(())
}

fn check_private_use<'a>(
    mut subtags: impl Iterator<Item = &'a str>,
) -> Result<(), SourceContextError> {
    if subtags.next().is_some_and(|part| alphanumeric(part, 1, 8))
        && subtags.all(|part| alphanumeric(part, 1, 8))
    {
        Ok(())
    } else {
        Err(SourceContextError::InvalidLocale)
    }
}

fn alphabetic(part: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_alphabetic())
}

fn alphanumeric(part: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&part.len()) && part.bytes().all(|byte| byte.is_ascii_alphanumeric())
}

#[cfg(test)]
mod creator_lookup_tests {
    use super::{normalize_speaker_name, SourceIdentity};

    #[test]
    fn creator_lookup_name_ignores_case_composition_and_spacing() {
        let creator = SourceIdentity::new("Álice  Quinn".into()).expect("valid creator");
        for spelling in ["álice quinn", "ÁLICE Quinn", "A\u{301}lice   quinn"] {
            assert_eq!(normalize_speaker_name(spelling), creator.lookup_name());
        }
        assert_eq!(creator.lookup_name(), "álice quinn");
    }

    #[test]
    fn creator_lookup_name_keeps_every_word_of_the_name() {
        for name in [
            "The Weeknd",
            "Die Ärzte",
            "Los Lobos",
            "La Oreja de Van Gogh",
        ] {
            let creator = SourceIdentity::new(name.into()).expect("valid creator");
            assert_eq!(creator.lookup_name(), name.to_lowercase());
        }
    }
}
