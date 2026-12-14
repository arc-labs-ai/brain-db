use std::fmt;
use std::str::Split;

use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use smallvec::SmallVec;
use thiserror::Error;

use crate::time::SourceTime;

const MAX_IDENTIFIER_BYTES: usize = 256;
const MAX_CAPTION_BYTES: usize = 4096;
const MAX_ATTACHMENTS: usize = 16;

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SourceContextError {
    #[error("locale must be a well-formed BCP-47 tag of at most {MAX_IDENTIFIER_BYTES} bytes")]
    InvalidLocale,
    #[error("{field} must be nonblank, contain no control characters, and fit in {MAX_IDENTIFIER_BYTES} bytes")]
    InvalidIdentifier { field: &'static str },
    #[error("document requires an id or title")]
    MissingDocumentIdentity,
    #[error("attachment caption exceeds {MAX_CAPTION_BYTES} bytes")]
    CaptionTooLong,
    #[error("source context allows at most {MAX_ATTACHMENTS} attachments")]
    TooManyAttachments,
}

/// Provenance supplied with an utterance. Citations address the utterance bytes.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SourceContextFields")]
pub struct SourceContext {
    #[serde(skip_serializing_if = "Option::is_none")]
    said_at: Option<SourceTime>,
    #[serde(skip_serializing_if = "Option::is_none")]
    locale: Option<Locale>,
    #[serde(skip_serializing_if = "Option::is_none")]
    speaker: Option<SourceIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    listener: Option<SourceIdentity>,
    #[serde(skip_serializing_if = "Option::is_none")]
    document: Option<SourceDocument>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<SourceAttachment>,
}

impl SourceContext {
    pub fn new(
        said_at: Option<SourceTime>,
        locale: Option<Locale>,
        speaker: Option<SourceIdentity>,
        listener: Option<SourceIdentity>,
        document: Option<SourceDocument>,
        attachments: Vec<SourceAttachment>,
    ) -> Result<Self, SourceContextError> {
        check_attachment_count(attachments.len())?;
        Ok(Self {
            said_at,
            locale,
            speaker,
            listener,
            document,
            attachments,
        })
    }

    #[must_use]
    pub const fn said_at(&self) -> Option<&SourceTime> {
        self.said_at.as_ref()
    }

    #[must_use]
    pub const fn locale(&self) -> Option<&Locale> {
        self.locale.as_ref()
    }

    #[must_use]
    pub const fn speaker(&self) -> Option<&SourceIdentity> {
        self.speaker.as_ref()
    }

    #[must_use]
    pub const fn listener(&self) -> Option<&SourceIdentity> {
        self.listener.as_ref()
    }

    #[must_use]
    pub const fn document(&self) -> Option<&SourceDocument> {
        self.document.as_ref()
    }

    #[must_use]
    pub fn attachments(&self) -> &[SourceAttachment] {
        &self.attachments
    }
}

#[derive(Deserialize)]
struct SourceContextFields {
    said_at: Option<SourceTime>,
    locale: Option<Locale>,
    speaker: Option<SourceIdentity>,
    listener: Option<SourceIdentity>,
    document: Option<SourceDocument>,
    #[serde(default, deserialize_with = "deserialize_attachments")]
    attachments: Vec<SourceAttachment>,
}

impl TryFrom<SourceContextFields> for SourceContext {
    type Error = SourceContextError;

    fn try_from(fields: SourceContextFields) -> Result<Self, Self::Error> {
        Self::new(
            fields.said_at,
            fields.locale,
            fields.speaker,
            fields.listener,
            fields.document,
            fields.attachments,
        )
    }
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
}

impl TryFrom<String> for SourceIdentity {
    type Error = SourceContextError;

    fn try_from(name: String) -> Result<Self, Self::Error> {
        Self::new(name)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SourceDocumentFields")]
pub struct SourceDocument {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    title: Option<String>,
}

impl SourceDocument {
    pub fn new(id: Option<String>, title: Option<String>) -> Result<Self, SourceContextError> {
        if id.is_none() && title.is_none() {
            return Err(SourceContextError::MissingDocumentIdentity);
        }
        if let Some(id) = &id {
            check_identifier("document.id", id)?;
        }
        if let Some(title) = &title {
            check_identifier("document.title", title)?;
        }
        Ok(Self { id, title })
    }

    #[must_use]
    pub fn id(&self) -> Option<&str> {
        self.id.as_deref()
    }

    #[must_use]
    pub fn title(&self) -> Option<&str> {
        self.title.as_deref()
    }
}

#[derive(Deserialize)]
struct SourceDocumentFields {
    id: Option<String>,
    title: Option<String>,
}

impl TryFrom<SourceDocumentFields> for SourceDocument {
    type Error = SourceContextError;

    fn try_from(fields: SourceDocumentFields) -> Result<Self, Self::Error> {
        Self::new(fields.id, fields.title)
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "SourceAttachmentFields")]
pub struct SourceAttachment {
    kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    caption: Option<String>,
}

impl SourceAttachment {
    pub fn new(kind: String, caption: Option<String>) -> Result<Self, SourceContextError> {
        check_identifier("attachment.kind", &kind)?;
        if caption
            .as_ref()
            .is_some_and(|text| text.len() > MAX_CAPTION_BYTES)
        {
            return Err(SourceContextError::CaptionTooLong);
        }
        Ok(Self { kind, caption })
    }

    #[must_use]
    pub fn kind(&self) -> &str {
        &self.kind
    }

    #[must_use]
    pub fn caption(&self) -> Option<&str> {
        self.caption.as_deref()
    }
}

#[derive(Deserialize)]
struct SourceAttachmentFields {
    kind: String,
    caption: Option<String>,
}

impl TryFrom<SourceAttachmentFields> for SourceAttachment {
    type Error = SourceContextError;

    fn try_from(fields: SourceAttachmentFields) -> Result<Self, Self::Error> {
        Self::new(fields.kind, fields.caption)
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

fn check_attachment_count(count: usize) -> Result<(), SourceContextError> {
    if count > MAX_ATTACHMENTS {
        return Err(SourceContextError::TooManyAttachments);
    }
    Ok(())
}

fn deserialize_attachments<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<SourceAttachment>, D::Error> {
    struct AttachmentsVisitor;

    impl<'de> Visitor<'de> for AttachmentsVisitor {
        type Value = Vec<SourceAttachment>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(formatter, "at most {MAX_ATTACHMENTS} source attachments")
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
            let count = seq.size_hint().unwrap_or_default();
            check_attachment_count(count).map_err(de::Error::custom)?;
            let mut attachments = Vec::with_capacity(count);
            while attachments.len() < MAX_ATTACHMENTS {
                let Some(attachment) = seq.next_element()? else {
                    return Ok(attachments);
                };
                attachments.push(attachment);
            }
            if seq.next_element::<de::IgnoredAny>()?.is_some() {
                return Err(de::Error::custom(SourceContextError::TooManyAttachments));
            }
            Ok(attachments)
        }
    }

    deserializer.deserialize_seq(AttachmentsVisitor)
}

/// A well-formed BCP-47 tag with any explicitly supplied region.
#[derive(Clone, Debug, Eq, PartialEq, Deserialize)]
#[serde(try_from = "String")]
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

impl Serialize for Locale {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.tag)
    }
}

fn parse_locale_region(tag: &str) -> Result<Option<(u8, u8)>, SourceContextError> {
    use SourceContextError::InvalidLocale;

    let mut subtags = tag.split('-').peekable();
    if subtags
        .next_if(|part| part.eq_ignore_ascii_case("x"))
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
