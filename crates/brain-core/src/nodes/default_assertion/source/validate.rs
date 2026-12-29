use thiserror::Error;

use crate::nodes::source_context::{Locale, SourceIdentity};
use crate::time::{Span, SpanError, TimePoint, TimePrecision};

use super::super::Zone;
use super::{
    AgentKind, Attachment, AudienceMember, CreatedAt, IngestedAt, ReferenceBasis, ReferenceTime,
    SegmentSource, Source, SourceContext, SourceContextParts, Utterance,
};

const MAX_IDENTIFIER_BYTES: usize = 256;
const MAX_ATTACHMENT_TEXT_BYTES: usize = 4096;
const MAX_ATTACHMENTS: usize = 16;

#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum SourceContextError {
    #[error("{field} must be nonblank, contain no control characters, and fit in {MAX_IDENTIFIER_BYTES} bytes")]
    InvalidIdentifier { field: &'static str },
    #[error("source requires an id or title")]
    MissingSourceIdentity,
    #[error("attachment text exceeds {MAX_ATTACHMENT_TEXT_BYTES} bytes")]
    AttachmentTextTooLong,
    #[error("attachment media_type must be a type and subtype")]
    InvalidMediaType,
    #[error("source context allows at most {MAX_ATTACHMENTS} attachments")]
    TooManyAttachments,
    #[error("lang must be a well-formed BCP 47 tag")]
    InvalidLanguage,
    #[error("region must be an alpha-2 or three-digit region code")]
    InvalidRegion,
    #[error("created_at has an invalid zone for its time basis")]
    InvalidCreatedAtZone,
    #[error("created_at requires a known point precision")]
    InvalidCreatedAtPrecision,
    #[error("segment span must identify a UTF-8 byte range in the memory text")]
    InvalidSegmentSpan(#[source] SpanError),
    #[error(
        "source context allows at most {} participants",
        super::MAX_PARTICIPANTS
    )]
    TooManyParticipants,
    #[error("source kind or creator kind is not a known kind")]
    UnknownKind,
}

impl SourceContext {
    pub fn new(parts: SourceContextParts, memory_text: &str) -> Result<Self, SourceContextError> {
        if parts.attachments.len() > MAX_ATTACHMENTS {
            return Err(SourceContextError::TooManyAttachments);
        }
        if let Some(source) = &parts.source {
            source.validate()?;
        }
        for attachment in &parts.attachments {
            attachment.validate()?;
        }
        if let Some(lang) = &parts.lang {
            if lang.len() > MAX_IDENTIFIER_BYTES {
                return Err(SourceContextError::InvalidLanguage);
            }
            Locale::new(lang.to_string()).map_err(|_| SourceContextError::InvalidLanguage)?;
        }
        if parts
            .region
            .as_deref()
            .is_some_and(|code| !valid_region(code))
        {
            return Err(SourceContextError::InvalidRegion);
        }
        for segment in &parts.segments {
            segment
                .span
                .slice(memory_text)
                .map_err(SourceContextError::InvalidSegmentSpan)?;
        }
        Ok(Self {
            parts,
            utterance: None,
        })
    }

    /// The same provenance with the utterance the writer declared.
    #[must_use]
    pub fn with_utterance(mut self, utterance: Utterance) -> Self {
        self.utterance = (!utterance.is_empty()).then(|| Box::new(utterance));
        self
    }

    #[must_use]
    pub fn utterance(&self) -> &Utterance {
        self.utterance
            .as_deref()
            .unwrap_or(&super::utterance::UNDECLARED)
    }

    /// The kind of agent the writer declares the creator to be; `None` when
    /// undeclared, which means unknown and is never defaulted.
    ///
    /// - Chat turn by a customer, `creator_kind=person` → `Some(Person)`.
    /// - Thermostat reading with no declared kind → `None`.
    #[must_use]
    pub fn creator_kind(&self) -> Option<AgentKind> {
        self.utterance().creator_kind()
    }

    /// The one agent the content addresses in the second person: the single
    /// primary audience member, else the single participant other than the
    /// speaker of `citation`. `None` when the context names no one or several.
    ///
    /// - Chat by Velk, participants `[Jivara, Velk]`, no audience → `Jivara`.
    /// - Group chat by Velk, participants `[Jivara, Velk, Li]` → `None`.
    #[must_use]
    pub fn addressee(&self, citation: Span) -> Option<&SourceIdentity> {
        if let Some(primary) = self.primary_audience() {
            return Some(primary);
        }
        let speaker = self.speaker(citation);
        let mut others = self
            .utterance()
            .participants()
            .iter()
            .filter(|participant| Some(*participant) != speaker);
        let other = others.next()?;
        others.next().is_none().then_some(other)
    }

    /// The agent speaking at `citation`: the one creator of the segments
    /// covering it, else the memory's creator.
    ///
    /// - Email "Fwd: I signed" with segment creator Ana over "I signed" → `Ana`.
    /// - Chat "I moved" by Velk → `Velk`.
    #[must_use]
    pub fn speaker(&self, citation: Span) -> Option<&SourceIdentity> {
        let mut creators = self
            .parts
            .segments
            .iter()
            .filter(|segment| segment.covers(citation))
            .filter_map(SegmentSource::creator);
        match creators.next() {
            Some(creator) => creators.all(|other| other == creator).then_some(creator),
            None => self.creator(),
        }
    }

    /// The text the memory's meaning is embedded from: the creator's name
    /// paired with the stored text, so a question naming the speaker meets a
    /// first-person turn, followed by each attachment's description on its
    /// own line, since what is attached is part of what the memory says. The
    /// stored text itself is unchanged.
    ///
    /// - Chat "I made pasta" by Jivara → `Jivara: I made pasta`.
    /// - Sensor "Flow 2 L/s" with no creator → `Flow 2 L/s`.
    /// - Chat "Check it out!" by Velk with a photo described "man with purple
    ///   hair" → `Velk: Check it out!` then `man with purple hair`.
    #[must_use]
    pub fn meaning_text<'a>(&self, text: &'a str) -> std::borrow::Cow<'a, str> {
        let described = self.described_attachments();
        if self.creator().is_none() && described.clone().next().is_none() {
            return text.into();
        }
        let mut meaning = match self.creator() {
            Some(creator) => format!("{}: {text}", creator.name()),
            None => text.to_owned(),
        };
        for description in described {
            meaning.push('\n');
            meaning.push_str(description);
        }
        meaning.into()
    }

    /// The nonblank descriptions of the memory's attachments, in the order
    /// they were supplied, trimmed. An attachment described only by
    /// whitespace says nothing and is skipped.
    pub fn described_attachments(&self) -> impl Iterator<Item = &str> + Clone {
        self.parts
            .attachments
            .iter()
            .map(|attachment| attachment.text.trim())
            .filter(|description| !description.is_empty())
    }

    #[must_use]
    pub const fn created_at(&self) -> Option<&CreatedAt> {
        self.parts.created_at.as_ref()
    }

    #[must_use]
    pub fn created_at_for(&self, citation: Span) -> Option<&CreatedAt> {
        let mut times = self
            .parts
            .segments
            .iter()
            .filter(|segment| segment.covers(citation))
            .filter_map(SegmentSource::created_at);
        let Some(time) = times.next() else {
            return self.created_at();
        };
        times.all(|other| other == time).then_some(time)
    }

    #[must_use]
    pub const fn creator(&self) -> Option<&SourceIdentity> {
        self.parts.creator.as_ref()
    }

    #[must_use]
    pub const fn submitter(&self) -> Option<&SourceIdentity> {
        self.parts.submitter.as_ref()
    }

    #[must_use]
    pub fn audience(&self) -> &[AudienceMember] {
        &self.parts.audience
    }

    #[must_use]
    pub fn primary_audience(&self) -> Option<&SourceIdentity> {
        let mut agents = self
            .parts
            .audience
            .iter()
            .filter(|member| member.primary)
            .map(|member| &member.agent);
        let agent = agents.next()?;
        agents.all(|other| other == agent).then_some(agent)
    }

    #[must_use]
    pub const fn source(&self) -> Option<&Source> {
        self.parts.source.as_ref()
    }

    #[must_use]
    pub fn attachments(&self) -> &[Attachment] {
        &self.parts.attachments
    }

    #[must_use]
    pub fn lang(&self) -> Option<&str> {
        self.parts.lang.as_deref()
    }

    #[must_use]
    pub fn region(&self) -> Option<&str> {
        self.parts.region.as_deref()
    }

    #[must_use]
    pub fn segments(&self) -> &[SegmentSource] {
        &self.parts.segments
    }

    /// The individuals the writer declared as taking part in the content,
    /// each once, in order: the creator with its declared kind, every segment
    /// creator, every audience member and every utterance participant. Never
    /// the organization, audience group or principal, which are not
    /// individuals taking part, and never anyone the text alone names.
    ///
    /// - Chat "I signed up" by Veyrana (person), participants `[Veyrana, Coravine]`
    ///   → `[(Veyrana, person), (Coravine, none)]`.
    /// - Sensor "Flow 2 L/s" with no creator → `[]`.
    #[must_use]
    pub fn declared_actors(&self) -> Vec<(&SourceIdentity, Option<AgentKind>)> {
        let mut actors: Vec<(&SourceIdentity, Option<AgentKind>)> = Vec::new();
        let creator = self
            .creator()
            .map(|creator| (creator, self.utterance().creator_kind()));
        let others = self
            .parts
            .segments
            .iter()
            .filter_map(SegmentSource::creator)
            .chain(self.parts.audience.iter().map(|member| &member.agent))
            .chain(self.utterance().participants())
            .map(|identity| (identity, None));
        for (identity, kind) in creator.into_iter().chain(others) {
            if !actors.iter().any(|(known, _)| *known == identity) {
                actors.push((identity, kind));
            }
        }
        actors
    }
}

impl CreatedAt {
    pub fn new(
        value: TimePoint,
        precision: TimePrecision,
        zone: Option<Zone>,
    ) -> Result<Self, SourceContextError> {
        if matches!(
            precision,
            TimePrecision::Unknown | TimePrecision::UnknownWithinRange
        ) {
            return Err(SourceContextError::InvalidCreatedAtPrecision);
        }
        match zone.as_ref() {
            Some(Zone::Iana(name)) if !valid_zone_name(name) => {
                return Err(SourceContextError::InvalidCreatedAtZone);
            }
            Some(Zone::Floating) if matches!(value, TimePoint::Instant(_)) => {
                return Err(SourceContextError::InvalidCreatedAtZone);
            }
            _ => {}
        }
        Ok(Self {
            value,
            precision,
            zone,
        })
    }

    #[must_use]
    pub const fn value(&self) -> TimePoint {
        self.value
    }

    #[must_use]
    pub const fn precision(&self) -> TimePrecision {
        self.precision
    }

    #[must_use]
    pub const fn zone(&self) -> Option<&Zone> {
        self.zone.as_ref()
    }

    /// The position of this time on the timeline in Unix nanoseconds, used to
    /// order said-at times: an instant as stored, a civil time shifted by its
    /// written UTC offset, and a civil time without one read as UTC.
    ///
    /// - Email sent `2026-04-02T09:00+02:00` → `2026-04-02T07:00Z`.
    /// - Chat stamped civil `2026-04-02T09:00`, no zone → `2026-04-02T09:00Z`.
    #[must_use]
    pub fn timeline_nanos(&self) -> i128 {
        match (self.value, &self.zone) {
            (TimePoint::Instant(nanos), _) => nanos,
            (TimePoint::Civil(civil), Some(Zone::Offset(offset))) => {
                civil.utc_nanos() - i128::from(offset.seconds_east()) * 1_000_000_000
            }
            (TimePoint::Civil(civil), _) => civil.utc_nanos(),
        }
    }
}

impl Source {
    fn validate(&self) -> Result<(), SourceContextError> {
        if self.id.is_none() && self.title.is_none() {
            return Err(SourceContextError::MissingSourceIdentity);
        }
        for (field, value) in [
            ("source.id", self.id.as_deref()),
            ("source.title", self.title.as_deref()),
            ("source.part_of", self.part_of.as_deref()),
        ] {
            if let Some(value) = value {
                check_identifier(field, value)?;
            }
        }
        Ok(())
    }
}

impl Attachment {
    fn validate(&self) -> Result<(), SourceContextError> {
        if self.text.len() > MAX_ATTACHMENT_TEXT_BYTES {
            return Err(SourceContextError::AttachmentTextTooLong);
        }
        if !self
            .media_type
            .split_once('/')
            .is_some_and(|(kind, subtype)| valid_media_name(kind) && valid_media_name(subtype))
        {
            return Err(SourceContextError::InvalidMediaType);
        }
        Ok(())
    }
}

impl SegmentSource {
    #[must_use]
    pub const fn new(
        span: Span,
        created_at: Option<CreatedAt>,
        creator: Option<SourceIdentity>,
    ) -> Self {
        Self {
            span,
            created_at,
            creator,
        }
    }

    #[must_use]
    pub const fn span(&self) -> Span {
        self.span
    }

    #[must_use]
    pub const fn created_at(&self) -> Option<&CreatedAt> {
        self.created_at.as_ref()
    }

    #[must_use]
    pub const fn creator(&self) -> Option<&SourceIdentity> {
        self.creator.as_ref()
    }

    fn covers(&self, citation: Span) -> bool {
        self.span.start() <= citation.start() && citation.end() <= self.span.end()
    }
}

impl ReferenceTime {
    /// The memory-wide reference: the source's `created_at`, else the ingestion time.
    #[must_use]
    pub fn of_memory(source: Option<&SourceContext>, ingested_at: IngestedAt) -> Self {
        source
            .and_then(SourceContext::created_at)
            .map_or_else(|| Self::ingested(ingested_at), Self::said)
    }

    /// The reference for a cited span: the covering segments' shared `created_at`, else the
    /// memory-wide reference. Covering segments that state different times give none.
    #[must_use]
    pub fn for_citation(
        source: Option<&SourceContext>,
        ingested_at: IngestedAt,
        citation: Span,
    ) -> Option<Self> {
        let mut times = source
            .into_iter()
            .flat_map(SourceContext::segments)
            .filter(|segment| segment.covers(citation))
            .filter_map(SegmentSource::created_at);
        match times.next() {
            Some(time) => times.all(|other| other == time).then(|| Self::said(time)),
            None => Some(Self::of_memory(source, ingested_at)),
        }
    }

    fn said(at: &CreatedAt) -> Self {
        Self {
            basis: ReferenceBasis::SaidAt,
            at: at.clone(),
        }
    }

    fn ingested(ingested_at: IngestedAt) -> Self {
        Self {
            basis: ReferenceBasis::IngestedAt,
            at: CreatedAt {
                value: TimePoint::Instant(i128::from(ingested_at.unix_nanos())),
                precision: TimePrecision::Nanos,
                zone: None,
            },
        }
    }

    #[must_use]
    pub const fn basis(&self) -> ReferenceBasis {
        self.basis
    }

    #[must_use]
    pub const fn at(&self) -> &CreatedAt {
        &self.at
    }
}

impl IngestedAt {
    #[must_use]
    pub const fn from_commit_clock(unix_nanos: u64) -> Self {
        Self(unix_nanos)
    }

    #[must_use]
    pub const fn unix_nanos(self) -> u64 {
        self.0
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

fn valid_media_name(name: &str) -> bool {
    let mut bytes = name.bytes();
    name.len() <= 127
        && bytes
            .next()
            .is_some_and(|byte| byte.is_ascii_alphanumeric())
        && bytes.all(|byte| byte.is_ascii_alphanumeric() || b"!#$&-^_.+".contains(&byte))
}

fn valid_region(code: &str) -> bool {
    match code.len() {
        2 => code.bytes().all(|byte| byte.is_ascii_alphabetic()),
        3 => code.bytes().all(|byte| byte.is_ascii_digit()),
        _ => false,
    }
}

fn valid_zone_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() < MAX_IDENTIFIER_BYTES
        && name.split('/').all(|part| {
            let mut bytes = part.bytes();
            !matches!(part, "." | "..")
                && bytes
                    .next()
                    .is_some_and(|byte| byte.is_ascii_alphabetic() || matches!(byte, b'.' | b'_'))
                && bytes.all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-' | b'+')
                })
        })
}
