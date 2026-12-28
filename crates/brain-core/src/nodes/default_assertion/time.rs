use crate::nodes::assertion_derivation::AssertionId;
use crate::time::{RecurrenceRule, Span, TimePrecision, ZoneOffset};

use crate::nodes::ReferenceBasis;

mod resolve;
mod yearless;

pub use resolve::{
    is_time_value, names_calendar_point, AssertionTimeBound, AssertionTimeBounds,
    AssertionTimeError,
};
pub use yearless::{weekday_from_reference, year_from_reference, YearSide};

/// The clock to which the projected interval applies.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionTimeAxis {
    Occurred,
    Valid,
    Recorded,
}

/// The source of a projected interval's position on its clock.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AssertionTimeAnchor {
    Absolute,
    SourceCreated(Option<crate::time::TimePoint>),
    SourceRecorded(Option<crate::time::TimePoint>),
    Assertion {
        ordinal: u32,
        relation: AnchorRelation,
    },
}

/// An assertion's time in a derived result.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectedAssertionTime {
    Unknown {
        axis: AssertionTimeAxis,
    },
    Stated {
        axis: AssertionTimeAxis,
        bounds: AssertionTimeBounds,
        precision: TimePrecision,
        approximate: bool,
        anchor: AssertionTimeAnchor,
    },
}

/// The time interval containing an event or during which a state holds.
///
/// - Ticket "Deploy on April 2, 2026" → `text=April 2, 2026, value=2026-04-02`.
/// - Clinical note "No fever in May 2026" → `text=May 2026, value=2026-05`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionTime {
    /// The original wording of the time expression when expressed.
    ///
    /// - Ticket "Deploy at noon" → `text=noon`.
    /// - Clinical note "No fever in May 2026" → `text=May 2026`.
    text: Option<Box<str>>,

    /// The half-open UTF-8 byte range of the time expression when cited.
    ///
    /// - Ticket "Deploy at noon" → `span=10..14`.
    /// - Clinical note "No fever in May 2026" → `span=12..20`.
    span: Option<Span>,

    /// The normalized EDTF level 1 value when available, preserving partial and open bounds.
    /// A clock time stated without a date is an ISO 8601 time of day (`Thh:mm[:ss[.f]]`,
    /// optional `Z` or offset); it has no position on the timeline, so its bounds stay
    /// unresolved.
    ///
    /// - Ticket "Deploy on April 2, 2026" → `value=2026-04-02`.
    /// - Clinical note "No fever since May 2026" → `value=2026-05/..`.
    /// - Chat "Our standup is at 9:30" → `value=T09:30`, `precision=minute`.
    /// - System event "Backups run nightly 02:00–03:00 UTC" → `value=T02:00Z/T03:00Z`.
    value: Option<Box<str>>,

    /// The level of temporal detail supported by the source.
    ///
    /// - Ticket "Deploy on April 2, 2026" → `precision=day`.
    /// - Clinical note "No fever in May 2026" → `precision=month`.
    precision: TimePrecision,

    /// The stated zone representation of the temporal value.
    ///
    /// - Ticket "Deploy at noon, local time" → `zone=floating`.
    /// - Sensor "Sample at 10:00+02:00" → `zone=offset(+02:00)`.
    zone: Zone,

    /// Whether the cited temporal value is approximate.
    ///
    /// - Chat "Mia called around noon" → `approximate=true`.
    /// - System event "Backup completed at 10:05Z" → `approximate=false`.
    approximate: bool,

    /// A stored temporal relation to another assertion.
    ///
    /// A proposal relative to the reference time uses the applicable segment or
    /// memory `created_at`, else the memory's `ingested_at`. The stored time keeps
    /// the cited expression and any normalized value, with this field unset.
    ///
    /// - Ticket "Deploy 10 min after backup" → `anchor.target=backup, anchor.relation=after`.
    /// - Clinical note "Pain until discharge" → `anchor.target=discharge, anchor.relation=until`.
    anchor: Option<TimeAnchor>,

    /// The stated precision marker, the explanation of the time anchor, and the clock the
    /// time was derived against.
    ///
    /// - Ticket "The restart happened during the window" → precision unknown_within_range.
    /// - Email "Today the gate remains open" → anchor as of the source creation date, reference said_at.
    /// - Chat "Paid rent last month" without a source time → reference ingested_at.
    explanation: Option<TimeExplanation>,

    /// How the time repeats, as an RFC 5545 recurrence rule, when it repeats.
    /// A repeating time names no single calendar day: its value is empty, a
    /// time of day, or the period over which the rule holds.
    ///
    /// - Team calendar "Design review is on the first Monday of each month" →
    ///   `rule=FREQ=MONTHLY;BYDAY=1MO`, `value` empty.
    /// - Ops runbook "Backups run every Sunday at 02:00" →
    ///   `rule=FREQ=WEEKLY;BYDAY=SU`, `value=T02:00`.
    /// - Clinical note "Dressing changed every 3 days from Dec 1" →
    ///   `rule=FREQ=DAILY;INTERVAL=3`, `value=2026-12-01/..`.
    rule: Option<RecurrenceRule>,

    /// Whether the time is the one the fact states or the memory's own time
    /// standing in for a fact that states none.
    ///
    /// - Ticket "Deploy on April 2, 2026" → `basis=stated`.
    /// - Clinical note "Patient reports dizziness", sent 2026-04-02 → `basis=memory_time`,
    ///   `value=2026-04-02`.
    basis: TimeBasis,
}

/// Which of the two times a fact can carry its stored time is: the time the
/// fact states (resolved against the memory's own timestamp when it is
/// relative), or the memory's time when the fact states none.
///
/// - Chat "I moved to Lisbon last week", sent 2026-04-09 → `Stated`.
/// - Ops log "disk usage is high", logged 2026-04-09T10:00 → `MemoryTime`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeBasis {
    Stated,
    MemoryTime,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct TimeExplanation {
    precision: Box<str>,
    anchor: Option<Box<str>>,
    reference: Option<ReferenceBasis>,
}

/// How a fact's time was derived: the precision label, the anchor explanation, and the
/// clock relative expressions resolved against. A citation inside segments that state
/// different times has no reference.
///
/// - Email "Call me next Monday" → `precision=day, anchor=next Monday after sending, reference=said_at`.
/// - Chat "Paid rent last month" → `precision=month, anchor=month before writing, reference=ingested_at`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TimeExplanationRef<'a> {
    pub precision: &'a str,
    pub anchor: Option<&'a str>,
    pub reference: Option<ReferenceBasis>,
}

/// A stored temporal relation to another assertion, with an optional duration.
///
/// - Ticket "Deploy 10 min after backup" → `target=backup, relation=after, offset=exact(PT10M)`.
/// - Clinical note "Pain until discharge" → `target=discharge, relation=until, offset=absent`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TimeAnchor {
    /// The scoped ID of the assertion that supplies the reference interval.
    /// The ID carries the memory, derivation generation, and assertion ordinal.
    ///
    /// - Ticket "Deploy 10 min after backup" → `target=backup assertion`.
    /// - Clinical note "Pain until discharge" → `target=discharge assertion`.
    target: AssertionId,

    /// The position of this assertion's time relative to the reference interval.
    ///
    /// - Ticket "Deploy 10 min after backup" → `relation=after`.
    /// - Clinical note "Pain until discharge" → `relation=until`.
    relation: AnchorRelation,

    /// The exact or maximum elapsed duration when a duration is given.
    ///
    /// - Ticket "Deploy 10 min after backup" → `offset=exact(PT10M)`.
    /// - Clinical note "Retest within 48 hours after discharge" → `offset=at_most(PT48H)`.
    offset: Option<AnchorOffset>,
}

/// The temporal relation between this assertion and its anchor.
///
/// - Ticket "Deploy after backup" → `relation=after`.
/// - Clinical note "Pain until discharge" → `relation=until`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorRelation {
    /// The assertion time lies before the anchor interval.
    ///
    /// - Ticket "Back up before deployment" → `relation=before`.
    /// - Clinical note "Vitals measured before surgery" → `relation=before`.
    Before,

    /// The assertion time lies after the anchor interval.
    ///
    /// - Ticket "Deploy after backup" → `relation=after`.
    /// - Clinical note "Retest after discharge" → `relation=after`.
    After,

    /// The assertion time lies within the anchor interval.
    ///
    /// - Clinical note "Pain during infusion" → `relation=during`.
    /// - Sensor "Flow spiked during the test" → `relation=during`.
    During,

    /// The assertion time shares the anchor's start boundary.
    ///
    /// - Ticket "Freeze started when cutover began" → `relation=starts`.
    /// - Research note "Sampling began at experiment start" → `relation=starts`.
    Starts,

    /// The assertion time shares the anchor's end boundary.
    ///
    /// - Clinical note "Monitoring ceased at the end of infusion" → `relation=ends`.
    /// - System event "Tracing ended when the job finished" → `relation=ends`.
    Ends,

    /// The anchor supplies the upper boundary of the assertion time.
    ///
    /// - Clinical note "Pain until discharge" → `relation=until`.
    /// - Ticket "Keep the freeze until cutover" → `relation=until`.
    Until,
}

/// An exact or upper-bounded ISO 8601 elapsed duration.
///
/// - Ticket "Deploy 10 min after backup" → `offset=exact(PT10M)`.
/// - Clinical note "Retest within 48 hours after discharge" → `offset=at_most(PT48H)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AnchorOffset {
    /// The stated duration fixes the temporal displacement.
    ///
    /// - Ticket "Deploy 10 min after backup" → `offset=exact(PT10M)`.
    /// - Research note "Sample two days after inoculation" → `offset=exact(P2D)`.
    Exact(
        /// The ISO 8601 duration giving the exact displacement.
        ///
        /// - Ticket "Deploy 10 min after backup" → `duration=PT10M`.
        /// - Research note "Sample two days after inoculation" → `duration=P2D`.
        Box<str>,
    ),

    /// The stated duration caps the temporal displacement.
    ///
    /// - Clinical note "Retest within 48 hours after discharge" → `offset=at_most(PT48H)`.
    /// - Legal filing "File within ten days after service" → `offset=at_most(P10D)`.
    AtMost(
        /// The ISO 8601 duration giving the maximum displacement.
        ///
        /// - Clinical note "Retest within 48 hours after discharge" → `duration=PT48H`.
        /// - Legal filing "File within ten days after service" → `duration=P10D`.
        Box<str>,
    ),
}

/// The time zone evidence for a civil or offset-qualified time.
///
/// - Email "Meet at noon in Europe/Paris" → `zone=iana(Europe/Paris)`.
/// - Sensor "Sample at 10:00+02:00" → `zone=offset(+02:00)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Zone {
    /// A named IANA zone identifies the civil-time rules.
    ///
    /// - Email "Meet at noon in Europe/Paris" → `zone=iana(Europe/Paris)`.
    /// - System event "Job runs at 03:00 America/New_York" → `zone=iana(America/New_York)`.
    Iana(
        /// The supplied IANA zone ID.
        ///
        /// - Email "Meet at noon in Europe/Paris" → `id=Europe/Paris`.
        /// - System event "Job runs at 03:00 America/New_York" → `id=America/New_York`.
        Box<str>,
    ),

    /// A fixed displacement from UTC qualifies the time.
    ///
    /// - Sensor "Sample at 10:00+02:00" → `zone=offset(+02:00)`.
    /// - Transaction "Posted at 07:10-05:00" → `zone=offset(-05:00)`.
    Offset(
        /// The checked UTC displacement.
        ///
        /// - Sensor "Sample at 10:00+02:00" → `seconds_east=7200`.
        /// - Transaction "Posted at 07:10-05:00" → `seconds_east=-18000`.
        ZoneOffset,
    ),

    /// A civil time is stated without a zone or UTC offset.
    ///
    /// - Ticket "Deploy at noon, local time" → `zone=floating`.
    /// - Clinical note "Check temperature at 08:00" → `zone=floating`.
    Floating,
}
