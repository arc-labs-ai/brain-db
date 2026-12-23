use crate::nodes::source_context::SourceIdentity;
use crate::time::{Span, TimePoint, TimePrecision};

use super::Zone;

mod derivation;
mod utterance;
mod validate;

pub use derivation::{derivation_text, CitationOrigin};
pub use utterance::{AgentKind, SourceKind, Utterance, UtteranceParts, MAX_PARTICIPANTS};
pub use validate::SourceContextError;

/// Provenance for a memory and its segments, separate from the memory text.
///
/// - Email "I signed the quote" → `creator=Ana, submitter=mail bridge`.
/// - Sensor "Flow 2 L/s" → `creator=probe A, created_at=device timestamp`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceContext {
    /// The validated provenance for the memory and its cited segments.
    ///
    /// - Email "I signed the quote" → `parts.creator=Ana, parts.submitter=mail bridge`.
    /// - Sensor "Flow 2 L/s" → `parts.creator=probe A, parts.created_at=device timestamp`.
    parts: SourceContextParts,

    /// Who takes part in the content and what kind of content it is.
    ///
    /// - Chat "I moved" by Nate to Joanna → `utterance.source_kind=conversation_turn`.
    /// - Policy "We require badges" → `utterance.organization=Acme`.
    ///
    /// `None` when the writer declared none; most contexts carry none.
    utterance: Option<Box<Utterance>>,
}

/// The source-supplied provenance presented for validation.
///
/// - Email "I signed the quote" → `creator=Ana, submitter=mail bridge`.
/// - Sensor "Flow 2 L/s" → `creator=probe A, created_at=device timestamp`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SourceContextParts {
    /// When the memory content was produced according to the source.
    ///
    /// - Email "I signed the quote" → `created_at=message sent time`.
    /// - Sensor "Flow 2 L/s" → `created_at=device result time`.
    pub created_at: Option<CreatedAt>,

    /// The original agent that produced the memory content.
    ///
    /// - Email "I signed the quote" → `creator=Ana`.
    /// - Sensor "Flow 2 L/s" → `creator=probe A`.
    pub creator: Option<SourceIdentity>,

    /// The agent that transmitted the content to Brain when identified.
    ///
    /// - Email "Forwarded: I signed the quote" → `submitter=mail bridge`.
    /// - Sensor "Flow 2 L/s" → `submitter=telemetry collector`.
    pub submitter: Option<SourceIdentity>,

    /// The identified primary and secondary recipients supplied by the source.
    ///
    /// - Email "Please sign this" → `audience=[Ana:primary, Li:secondary]`.
    /// - Ticket "Please clear the queue" → `audience=[responder:primary]`.
    pub audience: Vec<AudienceMember>,

    /// The record that supplies the memory and its enclosing source when known.
    ///
    /// - Email "Please sign this" → `source.id=message-7, source.part_of=thread-2`.
    /// - Legal filing "Motion for extension" → `source.id=filing-9, source.part_of=case-3`.
    pub source: Option<Source>,

    /// Supplementary attachment descriptions supplied outside the memory text.
    ///
    /// - Email "Here is the quote" → `attachments=[quote PDF]`.
    /// - Ticket "The display flickers" → `attachments=[flicker screenshot]`.
    pub attachments: Vec<Attachment>,

    /// The language tag of the content when provided.
    ///
    /// - Email "Please sign this" → `lang=en`.
    /// - Clinical note "Sin fiebre" → `lang=es`.
    pub lang: Option<Box<str>>,

    /// The source region used for local conventions when provided.
    ///
    /// - Sensor "Flow 2 L/s" → `region=BR`.
    /// - Legal filing "Motion for extension" → `region=GB`.
    pub region: Option<Box<str>>,

    /// Creation provenance scoped to cited byte ranges within the memory.
    ///
    /// - Email "Forwarded: I signed" → `segments=[span 11..19, creator Ana]`.
    /// - Legal filing "Witness: I saw it" → `segments=[span 9..17, creator witness]`.
    pub segments: Vec<SegmentSource>,
}

/// The source-supplied time of content creation at its stated precision.
///
/// - Email "I signed the quote" → `value=2026-04-02T09:00+02:00, precision=minute`.
/// - Sensor "Flow 2 L/s" → `value=2026-04-02T09:00:03Z, precision=second`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CreatedAt {
    /// The reported time as a civil value or absolute instant.
    ///
    /// - Email "I signed the quote" → `value=civil(2026-04-02T09:00)`.
    /// - Sensor "Flow 2 L/s" → `value=instant(2026-04-02T09:00:03Z)`.
    value: TimePoint,

    /// The supported detail of the source creation time.
    ///
    /// - Email "I signed the quote" → `precision=minute`.
    /// - Sensor "Flow 2 L/s" → `precision=second`.
    precision: TimePrecision,

    /// The zone supplied with the source creation time when known.
    ///
    /// - Email "I signed the quote" → `zone=iana(Europe/Paris)`.
    /// - Sensor "Flow 2 L/s" → `zone=offset(+00:00)`.
    zone: Option<Zone>,
}

/// One identified recipient and whether the source addresses that recipient directly.
///
/// - Email "Please sign this" → `agent=Ana, primary=true`.
/// - Ticket "Please clear the queue" → `agent=observer, primary=false`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AudienceMember {
    /// The source identity of the recipient.
    ///
    /// - Email "Please sign this" → `agent=Ana`.
    /// - Ticket "Please clear the queue" → `agent=observer`.
    pub agent: SourceIdentity,

    /// Whether the source marks the recipient as a direct addressee.
    ///
    /// - Email "Please sign this" → `primary=true for Ana in To`.
    /// - Ticket "Please clear the queue" → `primary=false for observer`.
    pub primary: bool,
}

/// The record that contributes the memory, with optional parent provenance.
///
/// - Email "Please sign this" → `id=message-7, part_of=thread-2`.
/// - Legal filing "Motion for extension" → `id=filing-9, part_of=case-3`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Source {
    /// The source system's identifier for the contributing record.
    ///
    /// - Email "Please sign this" → `id=message-7`.
    /// - Legal filing "Motion for extension" → `id=filing-9`.
    pub id: Option<Box<str>>,

    /// The supplied title or subject of the contributing record.
    ///
    /// - Email "Please sign this" → `title=Quote approval`.
    /// - Legal filing "Motion for extension" → `title=Motion for extension`.
    pub title: Option<Box<str>>,

    /// The containing source record's identifier when supplied.
    ///
    /// - Email "Please sign this" → `part_of=thread-2`.
    /// - Legal filing "Motion for extension" → `part_of=case-3`.
    pub part_of: Option<Box<str>>,
}

/// Supplementary text identifying or describing a source attachment.
///
/// - Email "Here is the quote" → `text=Signed quote, media_type=application/pdf`.
/// - Ticket "The display flickers" → `text=Flicker screenshot, media_type=image/png`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Attachment {
    /// The supplied text describing the attachment.
    ///
    /// - Email "Here is the quote" → `text=Signed quote`.
    /// - Ticket "The display flickers" → `text=Flicker screenshot`.
    pub text: Box<str>,

    /// The supplied media type of the attachment.
    ///
    /// - Email "Here is the quote" → `media_type=application/pdf`.
    /// - Ticket "The display flickers" → `media_type=image/png`.
    pub media_type: Box<str>,
}

/// The creation provenance of a cited portion of the memory.
///
/// - Email "Forwarded: I signed" → `span=11..19, creator=Ana`.
/// - Legal filing "Witness: I saw it" → `span=9..17, creator=witness`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SegmentSource {
    /// The UTF-8 byte range covered by this segment's provenance.
    ///
    /// - Email "Forwarded: I signed" → `span=11..19`.
    /// - Legal filing "Witness: I saw it" → `span=9..17`.
    span: Span,

    /// The source creation time applicable within this segment when supplied.
    ///
    /// - Email "Forwarded: I signed" → `created_at=original message time`.
    /// - Legal filing "Witness: I saw it" → `created_at=testimony time`.
    created_at: Option<CreatedAt>,

    /// The agent who originally produced this segment.
    ///
    /// - Email "Forwarded: I signed" → `creator=Ana`.
    /// - Legal filing "Witness: I saw it" → `creator=witness`.
    creator: Option<SourceIdentity>,
}

/// The clock a memory's relative and partial times resolve against.
///
/// - Email "Call me next Monday" with a sent time → `basis=said_at`.
/// - Chat "Paid rent last month" with no source time → `basis=ingested_at`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ReferenceBasis {
    /// The source's own creation time, from the covering segment or the memory.
    ///
    /// - Email "Call me next Monday" → `reference=message sent time`.
    /// - Legal filing "Witness: I saw it yesterday" → `reference=testimony time`.
    SaidAt,

    /// Brain's acceptance time of the memory, used when the source states none.
    ///
    /// - Chat "Paid rent last month" → `reference=Brain commit time`.
    /// - Sensor log "Valve stuck since Tuesday" → `reference=Brain commit time`.
    IngestedAt,
}

/// The reference time that relative and partial expressions in a memory resolve against.
///
/// - Email "Call me next Monday" sent 2026-04-02 → `basis=said_at, at=2026-04-02`.
/// - Chat "Paid rent last month" accepted 2026-12-16 → `basis=ingested_at, at=2026-12-16`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReferenceTime {
    /// Which clock supplied the reference.
    ///
    /// - Email "Call me next Monday" → `basis=said_at`.
    /// - Chat "Paid rent last month" → `basis=ingested_at`.
    basis: ReferenceBasis,

    /// The reference point at its known precision and zone.
    ///
    /// - Email "Call me next Monday" → `at=2026-04-02T09:00+02:00, precision=minute`.
    /// - Chat "Paid rent last month" → `at=instant(2026-12-16T10:00:00.000000123Z), precision=nanos`.
    at: CreatedAt,
}

/// Brain's acceptance timestamp in Unix nanoseconds.
///
/// - System event "Backup completed" → `ingested_at=Brain commit time`.
/// - Transaction "Refund issued" → `ingested_at=Brain commit time`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct IngestedAt(
    /// The commit clock stamp in nanoseconds since the Unix epoch.
    ///
    /// - System event "Backup completed" → `ingested_at=1775124000000000123`.
    /// - Transaction "Refund issued" → `ingested_at=1775124001000000456`.
    u64,
);
