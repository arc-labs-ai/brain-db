use std::num::NonZeroU32;

use brain_core::ids::{EntityId, MemoryId};
use brain_core::nodes::assertion_derivation::{
    DerivationGeneration, DerivationKey, SchemaGenerationId,
};
use brain_core::nodes::{
    Assertion, AssertionError, AssertionKind, AssertionParts, AssertionPredicate, AssertionTime,
    AssertionTimeBound, AssertionTimeError, Attribution, AttributionAgent, AttributionBasis,
    Circumstance, Citation, CitedValue, CreatedAt, Fallback, IngestedAt, Link, LinkKind, Modality,
    Polarity, PredicateResolution, Quantity, QuantityBound, QuantityParts, QuantitySpans,
    QuantityUnit, QuantityValue, Recurrence, ReferenceBasis, ReferenceTime, Role, SegmentSource,
    SourceContext, SourceContextParts, StructuralSlot, Value, ValueError, Zone,
};
use brain_core::time::{
    resolve, resolve_absolute, resolve_in_calendar, Alignment, AnchorFailure, Bound, CivilDateTime,
    Direction, EventTime, Hemisphere, PartOfDay, RelativeAnchor, RelativeTimeAnchor, Season,
    SourceTime, Span, SpanError, TimeAnchor, TimeError, TimeExpression, TimeExtent, TimeInterval,
    TimePoint, TimePrecision, TimeUnit, UnknownTimeReason, ZoneOffset,
};
use brain_core::{Memory, MemoryKind, Salience, SessionId, SpaceId};

const ABSENT_ANCHOR: EventTime =
    EventTime::Unknown(UnknownTimeReason::MissingAnchor(AnchorFailure::Absent));
const COARSE_ANCHOR: EventTime = EventTime::Unknown(UnknownTimeReason::MissingAnchor(
    AnchorFailure::AnchorTooCoarse,
));
const SECOND: i128 = 1_000_000_000;

fn span(start: u32, end: u32) -> Span {
    Span::new(start, end).unwrap()
}

fn citation(text: &str, quote: &str) -> Span {
    let start = text.find(quote).unwrap();
    span(
        start.try_into().unwrap(),
        (start + quote.len()).try_into().unwrap(),
    )
}

fn civil(year: i32, month: u8, day: u8, hour: u8, minute: u8) -> CivilDateTime {
    CivilDateTime::new(year, month, day, hour, minute, 0, 0).unwrap()
}

fn utc(seconds: i128) -> TimePoint {
    TimePoint::Instant(seconds * SECOND)
}

fn created_at_utc(seconds: i128) -> SourceTime {
    SourceTime::Instant {
        nanos: seconds * SECOND,
        precision: TimePrecision::Minute,
        zone: Some(ZoneOffset::UTC),
    }
}

fn from_created_at(
    quote: Span,
    offset: i32,
    unit: TimeUnit,
    align: Alignment,
    direction: Direction,
) -> TimeExpression {
    TimeExpression::relative(
        RelativeAnchor::CreatedAt,
        offset,
        unit,
        align,
        direction,
        TimeExtent::Point,
        false,
        quote,
    )
    .unwrap()
}

fn resolved(
    start: Bound,
    end: Bound,
    precision: TimePrecision,
    quote: Span,
    anchor: TimeAnchor,
    approximate: bool,
) -> EventTime {
    EventTime::Resolved {
        interval: TimeInterval::new(start, end).unwrap(),
        precision,
        approximate,
        quote,
        anchor,
    }
}

fn utc_range(
    start: i128,
    end: i128,
    precision: TimePrecision,
    quote: Span,
    anchor: TimeAnchor,
    approximate: bool,
) -> EventTime {
    resolved(
        Bound::Closed(utc(start)),
        Bound::Closed(utc(end)),
        precision,
        quote,
        anchor,
        approximate,
    )
}

fn assert_observed_on(row: &str, created_at: &SourceTime, midnight_utc: i128) {
    let TimePoint::Instant(nanos) = created_at.point() else {
        panic!("{row} uses an instant source clock");
    };
    assert!(
        (midnight_utc * SECOND..(midnight_utc + 86_400) * SECOND).contains(&nanos),
        "{row} source clock falls on the authored observation date"
    );
    assert_eq!(
        EventTime::observed_as_of(Some(created_at)),
        EventTime::ObservedAt,
        "{row}"
    );
}

#[test]
fn this_morning_resolves_to_a_cited_interval() {
    let quote = citation(
        "Ran 5 km in 27 minutes this morning along the Charles River trail.",
        "this morning",
    );
    let created_at = created_at_utc(1_741_076_100);
    let expression = from_created_at(
        quote,
        0,
        TimeUnit::Day,
        Alignment::PartOfDay(PartOfDay::Morning),
        Direction::Within,
    );

    // The morning of 2025-03-04 is [06:00, 12:00) UTC.
    assert_eq!(
        resolve(&expression, &created_at, None),
        utc_range(
            1_741_068_000,
            1_741_089_600,
            TimePrecision::PartOfDay,
            quote,
            TimeAnchor::CreatedAt,
            false
        ),
    );
}

#[test]
fn arrival_and_observed_damage_resolve_independently() {
    let quote = citation(
        "My order #A-7731 arrived yesterday but the blender lid was cracked.",
        "yesterday",
    );
    let created_at = created_at_utc(1_732_111_320);
    let expression = from_created_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);

    // The arrival day is 2024-11-19 UTC. The damage was observed on 2024-11-20.
    assert_eq!(
        resolve(&expression, &created_at, None),
        utc_range(
            1_731_974_400,
            1_732_060_800,
            TimePrecision::Day,
            quote,
            TimeAnchor::CreatedAt,
            false
        ),
        "F02/A1"
    );
    assert_observed_on("F02/A2", &created_at, 1_732_060_800);
}

#[test]
fn deployment_validity_and_approximate_rollback_keep_distinct_bounds() {
    let text = "The payments-api deploy at 02:10 UTC rolled out v4.2, and checkout error rates rose to 7% until Marco rolled it back about forty minutes later.";
    let created_at = created_at_utc(1_749_721_200);
    let deploy_quote = citation(text, "at 02:10 UTC");
    let rollback_quote = citation(text, "about forty minutes later");
    let validity_quote = citation(text, "until Marco rolled it back about forty minutes later");

    // The deploy and rollback are at 02:10 and about 02:50 UTC on 2025-06-12.
    let deploy = resolve_absolute(&TimeExpression::absolute(
        utc(1_749_694_200),
        TimePrecision::Minute,
        deploy_quote,
    ));
    assert_eq!(
        deploy,
        utc_range(
            1_749_694_200,
            1_749_694_260,
            TimePrecision::Minute,
            deploy_quote,
            TimeAnchor::Absolute,
            false
        ),
        "F03/A1"
    );

    let deploy_anchor = RelativeTimeAnchor::new(1, deploy, Some(ZoneOffset::UTC)).unwrap();
    let rollback_expression = TimeExpression::relative(
        RelativeAnchor::Assertion(1),
        40,
        TimeUnit::Minute,
        Alignment::None,
        Direction::Future,
        TimeExtent::Point,
        true,
        rollback_quote,
    )
    .unwrap();
    let rollback = resolve(&rollback_expression, &created_at, Some(deploy_anchor));
    assert_eq!(
        rollback,
        utc_range(
            1_749_696_600,
            1_749_696_660,
            TimePrecision::Minute,
            rollback_quote,
            TimeAnchor::RelativeTo(1),
            true
        ),
        "F03/A3"
    );

    let rollback_anchor = RelativeTimeAnchor::new(3, rollback, Some(ZoneOffset::UTC)).unwrap();
    assert_eq!(
        deploy_anchor.between(rollback_anchor, validity_quote),
        utc_range(
            1_749_694_200,
            1_749_696_600,
            TimePrecision::Minute,
            validity_quote,
            TimeAnchor::BetweenAssertions { start: 1, end: 3 },
            true,
        ),
        "F03/A2 holds until the approximate rollback start"
    );
}

#[test]
fn two_week_state_ends_at_source_creation_and_observation_keeps_its_own_time() {
    let quote = citation(
        "Patient Jorge Ruiz reports chest tightness for the past two weeks, worse when climbing stairs; denies fever.",
        "for the past two weeks",
    );
    let created_at = created_at_utc(1_738_578_600);
    let expression = TimeExpression::relative(
        RelativeAnchor::CreatedAt,
        0,
        TimeUnit::Day,
        Alignment::None,
        Direction::Within,
        TimeExtent::Duration(NonZeroU32::new(2).unwrap(), TimeUnit::Week),
        false,
        quote,
    )
    .unwrap();

    // The two-week interval runs from 2025-01-20 10:30 to 2025-02-03 10:30 UTC.
    assert_eq!(
        resolve(&expression, &created_at, None),
        utc_range(
            1_737_369_000,
            1_738_578_600,
            TimePrecision::Day,
            quote,
            TimeAnchor::CreatedAt,
            false
        ),
        "F04/A1"
    );
    assert_observed_on("F04/A2", &created_at, 1_738_540_800);
}

#[test]
fn related_states_share_an_open_validity_start() {
    let text = "Rent for unit 4B goes up from $1,850 to $1,920 starting October 1st, and the parking spot is no longer included.";
    let quote = citation(text, "starting October 1st");
    let created_at = created_at_utc(1_725_037_200);
    // 2024-10-01 is 32 days after the source's 2024-08-30 local date.
    let expression = from_created_at(quote, 32, TimeUnit::Day, Alignment::None, Direction::Future);
    let expected = resolved(
        Bound::Closed(utc(1_727_740_800)),
        Bound::Open,
        TimePrecision::Day,
        quote,
        TimeAnchor::CreatedAt,
        false,
    );

    assert_eq!(
        resolve(&expression, &created_at, None).valid_from(),
        expected
    );
    for (row, clause, surface) in [
        (
            "F05/A1",
            "Rent for unit 4B goes up from $1,850 to $1,920",
            "goes up",
        ),
        (
            "F05/A2",
            "the parking spot is no longer included",
            "included",
        ),
    ] {
        let mut parts = assertion_parts(text);
        parts.text = clause.into();
        parts.span = citation(text, clause);
        let predicate_span = citation(text, surface);
        parts.predicate = Some(open_predicate(text, surface, predicate_span).unwrap());
        let time = cited_time(
            text,
            quote,
            "2024-10-01/..",
            TimePrecision::Day,
            Zone::Offset(ZoneOffset::UTC),
        );
        parts.circumstances = vec![Circumstance::Time(cited_value(
            Value::Time(Box::new(time)),
            Citation::Span(quote),
        ))];
        let assertion = Assertion::new(parts, text).unwrap();
        assert_eq!(assertion.text(), clause, "{row}");
        assert_eq!(assertion.span().slice(text).unwrap(), clause, "{row}");
        let time = assertion.time().unwrap();
        assert_eq!(time.span(), Some(quote), "{row}");
        assert_eq!(time.text(), Some("starting October 1st"), "{row}");
        let bounds = time.resolve(|_| None);
        assert_eq!(
            bounds.start(),
            AssertionTimeBound::Known(utc(1_727_740_800)),
            "{row}"
        );
        assert_eq!(bounds.end(), AssertionTimeBound::Open, "{row}");
    }
}

#[test]
fn rules_without_dates_and_agreements_without_starts_stay_unresolved() {
    let text = "Either party may terminate this Agreement on 60 days' written notice, except that Supplier may not terminate during the first contract year.";
    let created_at = created_at_utc(1_684_108_800);
    let quote = citation(text, "during the first contract year");
    let expression = TimeExpression::relative(
        RelativeAnchor::Assertion(0),
        0,
        TimeUnit::Year,
        Alignment::None,
        Direction::Within,
        TimeExtent::Point,
        false,
        quote,
    )
    .unwrap();

    assert_undated("F06/A1", "Either party may terminate this Agreement");
    assert_eq!(
        resolve(&expression, &created_at, None),
        ABSENT_ANCHOR,
        "F06/A2 requires the agreement start"
    );
    assert_eq!(
        expression.quote().slice(text).unwrap(),
        "during the first contract year"
    );
}

#[test]
fn previous_friday_resolves_while_unscheduled_future_events_stay_undated() {
    let quote = citation(
        "Ana turned down our offer last Friday — she's going with Stripe instead, but said she'd reconsider if we could match the remote policy.",
        "last Friday",
    );
    let created_at = created_at_utc(1_737_127_200);
    let expression = from_created_at(
        quote,
        1,
        TimeUnit::Week,
        Alignment::Weekday(5),
        Direction::Past,
    );

    // From Friday 2025-01-17 the previous Friday is 2025-01-10 UTC.
    assert_eq!(
        resolve(&expression, &created_at, None),
        utc_range(
            1_736_467_200,
            1_736_553_600,
            TimePrecision::Day,
            quote,
            TimeAnchor::CreatedAt,
            false
        ),
        "F07/A1"
    );
    assert_undated("F07/A2", "she's going with Stripe instead");
    assert_undated(
        "F07/A3",
        "she'd reconsider if we could match the remote policy",
    );
}

#[test]
fn noon_and_tomorrow_resolve_while_uncited_time_stays_unknown() {
    let text = "Truck 12 left the Memphis depot at noon with 18 pallets; 3 of them were for Acme and will be dropped at their Dallas warehouse tomorrow.";
    let created_at = created_at_utc(1_733_157_000);
    let noon = citation(text, "at noon");
    let tomorrow = citation(text, "tomorrow");

    // Noon on 2024-12-02 is four hour buckets before the 16:30 UTC source clock.
    let departure = from_created_at(noon, 4, TimeUnit::Hour, Alignment::None, Direction::Past);
    assert_eq!(
        resolve(&departure, &created_at, None),
        utc_range(
            1_733_140_800,
            1_733_144_400,
            TimePrecision::Hour,
            noon,
            TimeAnchor::CreatedAt,
            false
        ),
        "F08/A1"
    );
    assert_undated("F08/A2", "3 of them were for Acme");

    let delivery = from_created_at(
        tomorrow,
        1,
        TimeUnit::Day,
        Alignment::None,
        Direction::Future,
    );
    assert_eq!(
        resolve(&delivery, &created_at, None),
        utc_range(
            1_733_184_000,
            1_733_270_400,
            TimePrecision::Day,
            tomorrow,
            TimeAnchor::CreatedAt,
            false
        ),
        "F08/A3 on 2024-12-03 UTC"
    );
}

#[test]
fn shared_season_and_surgery_relative_order_preserve_uncertain_bounds() {
    let text = "My brother told me Dad didn't actually sell the cabin in Tahoe last spring like we thought — he only listed it, and pulled the listing after Mom's surgery in June.";
    let created_at = created_at_utc(1_694_288_700);
    let spring_quote = citation(text, "last spring");
    let spring = from_created_at(
        spring_quote,
        1,
        TimeUnit::Year,
        Alignment::Season(Season::Spring),
        Direction::Past,
    );
    let expected_spring = utc_range(
        1_677_628_800,
        1_685_577_600,
        TimePrecision::Season,
        spring_quote,
        TimeAnchor::CreatedAt,
        false,
    );
    let northern = source_hemisphere(Some("en"), Some("US"));
    for row in ["F09/A1", "F09/A2"] {
        assert_eq!(
            resolve_in_calendar(&spring, Some(&created_at), None, northern),
            expected_spring,
            "{row} refers to [2023-03-01, 2023-06-01) UTC"
        );
    }
    assert_eq!(
        resolve(&spring, &created_at, None),
        EventTime::Unknown(UnknownTimeReason::Ambiguous),
        "F09's date and UTC offset do not supply a hemisphere"
    );

    let june_quote = citation(text, "in June");
    let june = from_created_at(
        june_quote,
        0,
        TimeUnit::Year,
        Alignment::Month(6),
        Direction::Within,
    );
    let surgery = resolve(&june, &created_at, None);
    assert_eq!(
        surgery,
        utc_range(
            1_685_577_600,
            1_688_169_600,
            TimePrecision::Month,
            june_quote,
            TimeAnchor::CreatedAt,
            false
        ),
        "F09/A4 spans June 2023 UTC"
    );
    let surgery_anchor = RelativeTimeAnchor::new(4, surgery, Some(ZoneOffset::UTC)).unwrap();
    let after = citation(text, "after Mom's surgery in June");
    assert_eq!(
        surgery_anchor.after(after),
        resolved(
            Bound::Closed(utc(1_685_577_600)),
            Bound::Open,
            TimePrecision::Month,
            after,
            TimeAnchor::AfterAssertion(4),
            false,
        ),
        "F09/A3 orders the withdrawal after A4 without dating it to an exact June day"
    );

    let finer_relative = TimeExpression::relative(
        RelativeAnchor::Assertion(4),
        1,
        TimeUnit::Day,
        Alignment::None,
        Direction::Future,
        TimeExtent::Point,
        false,
        after,
    )
    .unwrap();
    assert_eq!(
        resolve(&finer_relative, &created_at, Some(surgery_anchor)),
        COARSE_ANCHOR
    );

    for (row, surface) in [
        ("F09/A5", "My brother"),
        ("F09/A6", "Dad"),
        ("F09/A7", "Mom"),
        ("F09/A8", "the cabin in Tahoe"),
    ] {
        assert_undated(row, surface);
    }
}

#[test]
fn observations_and_next_iso_week_keep_distinct_bounds() {
    let quote = citation(
        "Batch 7 of the catalyst lost about 40% activity after two freeze–thaw cycles, unlike batch 5, which held steady; if this holds for batch 8 we'll switch storage to −80 °C next week.",
        "next week",
    );
    let created_at = created_at_utc(1_745_327_100);
    assert_observed_on("F10/A1", &created_at, 1_745_280_000);
    assert_observed_on("F10/A2", &created_at, 1_745_280_000);
    let expression = from_created_at(quote, 1, TimeUnit::Week, Alignment::None, Direction::Future);
    assert_eq!(
        resolve(&expression, &created_at, None),
        utc_range(
            1_745_798_400,
            1_746_403_200,
            TimePrecision::Week,
            quote,
            TimeAnchor::CreatedAt,
            false
        ),
        "F10/A3 runs from Monday 2025-04-28 to Monday 2025-05-05 UTC"
    );
}

#[test]
fn relative_event_keeps_civil_source_minute_and_prior_civil_day() {
    let text = "Gosh, Jivara, your crew put on a great show! A great rehearsal can lift the mood for many days. Anyway, I took my ferrets to the dunes in Velsa yesterday! They usually bring me ease on the toughest workdays.";
    let value = TimePoint::Civil(civil(2022, 12, 11, 0, 6));
    let memory = Memory {
        id: MemoryId::pack(0, 1, 0),
        space: SpaceId::new(),
        session_id: SessionId::NONE,
        kind: MemoryKind::Episodic,
        salience: Salience::default(),
        text: Some(text.into()),
        ingested_at: IngestedAt::from_commit_clock(1_765_000_000_000_000_123),
        last_accessed_at_unix_ms: 0,
        source_context: Some(
            SourceContext::new(
                SourceContextParts {
                    created_at: Some(CreatedAt::new(value, TimePrecision::Minute, None).unwrap()),
                    ..source_parts()
                },
                text,
            )
            .unwrap(),
        ),
    };
    assert_eq!(memory.text.as_deref(), Some(text));
    assert_eq!(memory.ingested_at.unix_nanos(), 1_765_000_000_000_000_123);
    let created_at = memory
        .source_context
        .as_ref()
        .unwrap()
        .created_at()
        .unwrap();
    assert_eq!(created_at.value(), value);
    assert_eq!(created_at.precision(), TimePrecision::Minute);
    assert_eq!(created_at.zone(), None);
    let TimePoint::Civil(dt) = created_at.value() else {
        panic!("T38:4 source clock is civil 2022-12-11 00:06");
    };
    let clock = SourceTime::Civil {
        dt,
        precision: created_at.precision(),
    };
    let quote = citation(text, "yesterday");
    let expression = from_created_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);
    assert_eq!(
        resolve(&expression, &clock, None),
        resolved(
            Bound::Closed(TimePoint::Civil(civil(2022, 12, 10, 0, 0))),
            Bound::Closed(TimePoint::Civil(civil(2022, 12, 11, 0, 0))),
            TimePrecision::Day,
            quote,
            TimeAnchor::CreatedAt,
            false,
        ),
        "T38:4/E1 describes the previous civil day"
    );
    assert_undated("T38:4/S1", "They usually bring me ease");
    assert_undated("T38:4/R1", "my ferrets");
    assert_undated("T38:4/X1 (optional)", "your crew put on a fine show");
}

fn source_parts() -> SourceContextParts {
    SourceContextParts {
        created_at: None,
        creator: None,
        submitter: None,
        audience: vec![],
        source: None,
        attachments: vec![],
        lang: None,
        region: None,
        segments: vec![],
    }
}

fn source_hemisphere(lang: Option<&str>, region: Option<&str>) -> Option<Hemisphere> {
    let source = SourceContext::new(
        SourceContextParts {
            lang: lang.map(Box::from),
            region: region.map(Box::from),
            ..source_parts()
        },
        "record",
    )
    .unwrap();
    assert_eq!(source.lang(), lang);
    assert_eq!(source.region(), region);
    source.region().and_then(Hemisphere::from_region)
}

#[test]
fn source_region_season_requires_unambiguous_hemisphere() {
    let quote = span(0, 1);
    let created_at = SourceTime::Civil {
        dt: civil(2025, 1, 15, 12, 0),
        precision: TimePrecision::Minute,
    };
    let spring = from_created_at(
        quote,
        1,
        TimeUnit::Year,
        Alignment::Season(Season::Spring),
        Direction::Past,
    );
    assert_eq!(
        source_hemisphere(Some("en"), Some("US")),
        Some(Hemisphere::Northern)
    );
    assert_eq!(
        source_hemisphere(Some("en"), Some("AU")),
        Some(Hemisphere::Southern)
    );

    for (region, start_month, end_month) in [("US", 3, 6), ("AU", 9, 12)] {
        let expected = resolved(
            Bound::Closed(TimePoint::Civil(civil(2024, start_month, 1, 0, 0))),
            Bound::Closed(TimePoint::Civil(civil(2024, end_month, 1, 0, 0))),
            TimePrecision::Season,
            quote,
            TimeAnchor::CreatedAt,
            false,
        );
        assert_eq!(
            resolve_in_calendar(
                &spring,
                Some(&created_at),
                None,
                source_hemisphere(Some("en"), Some(region))
            ),
            expected,
            "{region}"
        );
    }
    for (lang, region) in [
        (Some("es"), Some("EC")),
        (Some("en"), None),
        (Some("es"), Some("419")),
        (None, None),
    ] {
        assert_eq!(
            resolve_in_calendar(
                &spring,
                Some(&created_at),
                None,
                source_hemisphere(lang, region)
            ),
            EventTime::Unknown(UnknownTimeReason::Ambiguous),
            "{lang:?}/{region:?}"
        );
    }
}

#[test]
fn part_of_day_buckets_are_disjoint() {
    let quote = span(0, 1);
    let at = |day, hour, minute| civil(2025, 3, day, hour, minute);
    for (point, part, start, end) in [
        (at(4, 6, 0), PartOfDay::Morning, at(4, 6, 0), at(4, 12, 0)),
        (
            at(4, 12, 0),
            PartOfDay::Afternoon,
            at(4, 12, 0),
            at(4, 18, 0),
        ),
        (at(4, 18, 0), PartOfDay::Evening, at(4, 18, 0), at(4, 22, 0)),
        (
            at(4, 21, 59),
            PartOfDay::Evening,
            at(4, 18, 0),
            at(4, 22, 0),
        ),
        (at(4, 22, 0), PartOfDay::Night, at(4, 22, 0), at(5, 6, 0)),
        (at(5, 0, 0), PartOfDay::Night, at(4, 22, 0), at(5, 6, 0)),
        (at(5, 5, 59), PartOfDay::Night, at(4, 22, 0), at(5, 6, 0)),
        (at(5, 6, 0), PartOfDay::Morning, at(5, 6, 0), at(5, 12, 0)),
    ] {
        let start = Bound::Closed(TimePoint::Civil(start));
        let end = Bound::Closed(TimePoint::Civil(end));
        let absolute =
            TimeExpression::absolute(TimePoint::Civil(point), TimePrecision::PartOfDay, quote);
        assert_eq!(
            resolve_absolute(&absolute),
            resolved(
                start,
                end,
                TimePrecision::PartOfDay,
                quote,
                TimeAnchor::Absolute,
                false
            ),
            "{point:?} belongs to {part:?}"
        );

        let created_at = SourceTime::Civil {
            dt: point,
            precision: TimePrecision::Minute,
        };
        let aligned = from_created_at(
            quote,
            0,
            TimeUnit::Day,
            Alignment::PartOfDay(part),
            Direction::Within,
        );
        assert_eq!(
            resolve(&aligned, &created_at, None),
            resolved(
                start,
                end,
                TimePrecision::PartOfDay,
                quote,
                TimeAnchor::CreatedAt,
                false
            ),
            "{point:?} aligned to {part:?}"
        );
    }
}

#[test]
fn time_unanchored_relative_is_unknown() {
    let quote = span(0, 1);
    let created_at = created_at_utc(1_738_578_600);
    let relative = from_created_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);
    assert_eq!(
        resolve_in_calendar(&relative, None, None, None),
        ABSENT_ANCHOR
    );

    let relative_to = TimeExpression::relative(
        RelativeAnchor::Assertion(9),
        1,
        TimeUnit::Day,
        Alignment::None,
        Direction::Future,
        TimeExtent::Point,
        false,
        quote,
    )
    .unwrap();
    let other_time = resolve_absolute(&TimeExpression::absolute(
        created_at.point(),
        TimePrecision::Day,
        quote,
    ));
    let other = RelativeTimeAnchor::new(8, other_time, Some(ZoneOffset::UTC)).unwrap();
    assert_eq!(resolve(&relative_to, &created_at, None), ABSENT_ANCHOR);
    assert_eq!(
        resolve(&relative_to, &created_at, Some(other)),
        ABSENT_ANCHOR
    );
    assert_eq!(EventTime::observed_as_of(None), ABSENT_ANCHOR);
}

#[test]
fn time_unparseable_never_defaults_to_created_at() {
    let quote = span(0, 1);
    let created_at = created_at_utc(1_738_578_600);
    assert!(serde_json::from_value::<TimeExpression>(serde_json::json!("記録")).is_err());
    let relative = from_created_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);
    let mut malformed = serde_json::to_value(relative).unwrap();
    malformed["Relative"]["offset"] = serde_json::json!(-1);
    let error = serde_json::from_value::<TimeExpression>(malformed).unwrap_err();
    assert!(error
        .to_string()
        .contains(&TimeError::MalformedRelativeExpression.to_string()));

    let unsupported = TimeExpression::absolute(
        TimePoint::Instant((i128::from(i64::MAX) + 1) * SECOND),
        TimePrecision::Second,
        quote,
    );
    assert_eq!(
        resolve(&unsupported, &created_at, None),
        EventTime::Unknown(UnknownTimeReason::Unsupported)
    );
    assert_undated("no structured expression", "記録");
}

#[test]
fn time_rejects_invalid_calendar_values_and_intervals() {
    assert_eq!(
        CivilDateTime::new(2025, 2, 29, 0, 0, 0, 0),
        Err(TimeError::CivilDateTimeOutOfRange)
    );
    assert_eq!(
        ZoneOffset::from_seconds(86_400),
        Err(TimeError::OffsetOutOfRange)
    );
    assert_eq!(
        ZoneOffset::from_seconds(-86_400),
        Err(TimeError::OffsetOutOfRange)
    );
    for (start, end) in [
        (Bound::Open, Bound::Open),
        (Bound::Closed(utc(2)), Bound::Closed(utc(1))),
        (Bound::Closed(utc(1)), Bound::Closed(utc(1))),
        (
            Bound::Closed(utc(1)),
            Bound::Closed(TimePoint::Civil(civil(2025, 1, 1, 0, 0))),
        ),
    ] {
        assert_eq!(
            TimeInterval::new(start, end),
            Err(TimeError::InvalidIntervalBounds)
        );
    }
    for (unit, alignment, extent) in [
        (TimeUnit::Week, Alignment::Weekday(8), TimeExtent::Point),
        (TimeUnit::Year, Alignment::Month(0), TimeExtent::Point),
        (
            TimeUnit::Hour,
            Alignment::PartOfDay(PartOfDay::Night),
            TimeExtent::Point,
        ),
        (
            TimeUnit::Week,
            Alignment::Weekday(5),
            TimeExtent::Duration(NonZeroU32::new(2).unwrap(), TimeUnit::Week),
        ),
    ] {
        assert_eq!(
            TimeExpression::relative(
                RelativeAnchor::CreatedAt,
                0,
                unit,
                alignment,
                Direction::Within,
                extent,
                false,
                span(0, 1),
            ),
            Err(TimeError::MalformedRelativeExpression)
        );
    }
    assert_eq!(
        RelativeTimeAnchor::new(1, EventTime::Unknown(UnknownTimeReason::NoExpression), None),
        Err(TimeError::UnusableAssertionAnchor)
    );
}

#[test]
fn time_local_calendar_needs_an_explicit_offset() {
    let quote = span(0, 1);
    let expression = from_created_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Future);
    let created_at = SourceTime::Instant {
        nanos: 23 * 3600 * SECOND,
        precision: TimePrecision::Hour,
        zone: None,
    };
    assert_eq!(
        resolve(&expression, &created_at, None),
        EventTime::Unknown(UnknownTimeReason::Ambiguous)
    );

    let offset = ZoneOffset::from_seconds(7200).unwrap();
    let local = SourceTime::Instant {
        nanos: 23 * 3600 * SECOND,
        precision: TimePrecision::Hour,
        zone: Some(offset),
    };
    assert_eq!(
        resolve(&expression, &local, None),
        utc_range(
            46 * 3600,
            70 * 3600,
            TimePrecision::Day,
            quote,
            TimeAnchor::CreatedAt,
            false
        )
    );
    let absolute = TimeExpression::absolute(created_at.point(), TimePrecision::Hour, quote);
    assert_eq!(
        resolve(&absolute, &created_at, None),
        utc_range(
            23 * 3600,
            24 * 3600,
            TimePrecision::Hour,
            quote,
            TimeAnchor::Absolute,
            false
        )
    );
}

#[test]
fn time_expiry_keeps_the_exclusive_upper_bound() {
    let text = "through February";
    let quote = citation(text, text);
    let expression = TimeExpression::absolute(
        TimePoint::Civil(civil(2024, 2, 1, 0, 0)),
        TimePrecision::Month,
        quote,
    );
    let expiry = resolve_absolute(&expression).valid_until();
    assert_eq!(
        expiry,
        resolved(
            Bound::Open,
            Bound::Closed(TimePoint::Civil(civil(2024, 3, 1, 0, 0))),
            TimePrecision::Month,
            quote,
            TimeAnchor::Absolute,
            false,
        )
    );
    let time = cited_time(
        text,
        quote,
        "../2024-02",
        TimePrecision::Month,
        Zone::Floating,
    );
    let bounds = time.resolve(|_| None);
    assert_eq!(bounds.start(), AssertionTimeBound::Open);
    assert_eq!(
        bounds.end(),
        AssertionTimeBound::Known(TimePoint::Civil(civil(2024, 3, 1, 0, 0)))
    );
    assert_eq!(ABSENT_ANCHOR.valid_from(), ABSENT_ANCHOR);
    assert_eq!(ABSENT_ANCHOR.valid_until(), ABSENT_ANCHOR);
}

fn assertion_parts(text: &str) -> AssertionParts {
    let first = span(
        0,
        text.chars().next().unwrap().len_utf8().try_into().unwrap(),
    );
    AssertionParts {
        id: 1,
        text: text.into(),
        span: span(0, text.len().try_into().unwrap()),
        kind: AssertionKind::State,
        predicate: Some(open_predicate(text, first.slice(text).unwrap(), first).unwrap()),
        roles: vec![],
        circumstances: vec![],
        polarity: Polarity::Positive,
        modality: Modality::Actual,
        recurrence: Recurrence::Single,
        property: None,
        attribution: vec![],
        links: vec![],
        nested: false,
        schema_generation: SchemaGenerationId::from_bytes([1; 32]),
        fallback: Fallback::Open,
    }
}

fn open_predicate(
    memory_text: &str,
    text: &str,
    span: Span,
) -> Result<AssertionPredicate, ValueError> {
    AssertionPredicate::new(
        "state".into(),
        "describe a state".into(),
        Some(text.into()),
        Some(span),
        "en".into(),
        PredicateResolution::Open,
        memory_text,
    )
}

fn cited_value(value: Value, citation: Citation) -> CitedValue {
    CitedValue {
        value,
        citation,
        schema_role: None,
        reference: None,
    }
}

fn cited_time(
    memory_text: &str,
    span: Span,
    value: &str,
    precision: TimePrecision,
    zone: Zone,
) -> AssertionTime {
    AssertionTime::new(
        Some(span.slice(memory_text).unwrap().into()),
        Some(span),
        Some(value.into()),
        precision,
        zone,
        false,
        None,
    )
    .unwrap()
}

fn assert_undated(row: &str, text: &str) {
    let assertion = Assertion::new(assertion_parts(text), text).unwrap();
    assert_eq!(assertion.time(), None, "{row}");
}

fn assert_value_citation(result: Result<impl std::fmt::Debug, ValueError>, field: &str, bad: Span) {
    assert!(
        matches!(
            result,
            Err(ValueError::Citation {
                field: actual_field,
                error: SpanError::InvalidSourceRange { start, end },
            }) if actual_field == field && start == bad.start() && end == bad.end()
        ),
        "{field}: {result:?}"
    );
}

#[test]
fn assertion_rejects_out_of_bounds_span() {
    let text = "診";
    let bad = span(0, 4);
    let mut parts = assertion_parts(text);
    parts.span = bad;
    assert!(matches!(
        Assertion::new(parts, text),
        Err(AssertionError::Citation {
            field: "assertion span",
            source: SpanError::InvalidSourceRange { start: 0, end: 4 },
        })
    ));

    let memory_text = "診断";
    let mut parts = assertion_parts(memory_text);
    parts.text = "A diagnosis was recorded.".into();
    let assertion = Assertion::new(parts.clone(), memory_text).unwrap();
    assert_eq!(assertion.text(), "A diagnosis was recorded.");
    assert_eq!(assertion.span().slice(memory_text).unwrap(), memory_text);
    assert!(matches!(
        Assertion::new(parts, text),
        Err(AssertionError::Citation {
            field: "assertion span",
            source: SpanError::InvalidSourceRange { start: 0, end: 6 },
        })
    ));
}

#[test]
fn assertion_rejects_split_utf8_citations() {
    let text = "é界";
    for bad in [span(0, 1), span(1, 2)] {
        let mut parts = assertion_parts(text);
        parts.span = bad;
        assert!(matches!(
            Assertion::new(parts, text),
            Err(AssertionError::Citation {
                field: "assertion span",
                ..
            })
        ));

        assert_value_citation(open_predicate(text, "x", bad), "predicate text", bad);

        let mut parts = assertion_parts(text);
        parts.attribution = vec![Attribution {
            agent: AttributionAgent::Literal("é".into()),
            basis: AttributionBasis::Reported,
            span: Some(bad),
        }];
        assert!(matches!(
            Assertion::new(parts, text),
            Err(AssertionError::Citation {
                field: "attribution span",
                ..
            })
        ));

        for value in [
            Value::Entity {
                id: EntityId::from_bytes([1; 16]),
                text: Some("é".into()),
                open_type: None,
            },
            Value::Literal("é".into()),
            Value::Literal("Descriptive phrase".into()),
        ] {
            let mut parts = assertion_parts(text);
            parts.roles = vec![Role::Subject(cited_value(value, Citation::Span(bad)))];
            assert!(matches!(
                Assertion::new(parts, text),
                Err(AssertionError::SlotValue {
                    slot: StructuralSlot::Subject,
                    source: ValueError::Citation {
                        field: "slot",
                        error: SpanError::InvalidSourceRange { start, end },
                    },
                }) if start == bad.start() && end == bad.end()
            ));
        }

        let good = span(0, 2);
        for (field, value, unit, of) in [
            ("quantity value", bad, good, good),
            ("quantity unit", good, bad, good),
            ("quantity referent", good, good, bad),
        ] {
            let quantity = quantity_parts(
                "1",
                "é",
                QuantitySpans {
                    value: Some(value),
                    unit: Some(unit),
                    of: Some(of),
                },
            );
            assert_value_citation(Quantity::new(quantity, text), field, bad);
        }

        for (value, kind) in [
            ("2024-02", AssertionKind::Event),
            ("2024-02/..", AssertionKind::State),
        ] {
            let time = AssertionTime::new(
                Some("x".into()),
                Some(bad),
                Some(value.into()),
                TimePrecision::Month,
                Zone::Floating,
                false,
                None,
            )
            .unwrap();
            let mut parts = assertion_parts(text);
            parts.kind = kind;
            parts.circumstances = vec![Circumstance::Time(cited_value(
                Value::Time(Box::new(time)),
                Citation::Span(bad),
            ))];
            assert!(matches!(
                Assertion::new(parts, text),
                Err(AssertionError::SlotValue {
                    slot: StructuralSlot::Time,
                    source: ValueError::Citation { field: "slot", .. },
                })
            ));
        }
    }
}

fn quantity_parts(value: &str, unit: &str, spans: QuantitySpans) -> QuantityParts {
    QuantityParts {
        value: QuantityValue::Value(value.into()),
        unit: QuantityUnit {
            text: unit.into(),
            code: None,
        },
        property: "measurement".into(),
        of: None,
        bound: QuantityBound::Exact,
        subset_of: None,
        inferred: false,
        derived: false,
        spans,
    }
}

#[test]
fn assertion_rejects_non_finite_quantity() {
    for value in ["NaN", "inf", "-inf"] {
        assert_eq!(
            Quantity::new(quantity_parts(value, "m", QuantitySpans::default()), "1 m"),
            Err(ValueError::Decimal)
        );
    }
    let spans = QuantitySpans {
        value: Some(span(0, 4)),
        ..QuantitySpans::default()
    };
    let quantity = Quantity::new(quantity_parts("-1.5", "m", spans), "-1.5 m").unwrap();
    assert_eq!(quantity.value(), &QuantityValue::Value("-1.5".into()));
}

#[test]
fn assertion_text_and_slot_filler_caps_are_inclusive_for_construction() {
    let mut parts = assertion_parts("1");
    parts.text = "".into();
    assert!(matches!(
        Assertion::new(parts, "1"),
        Err(AssertionError::EmptyText("assertion text"))
    ));

    let mut parts = assertion_parts("1");
    parts.text = "x".repeat(4096).into();
    let quantity = Quantity::new(
        quantity_parts(
            "1",
            "count",
            QuantitySpans {
                value: Some(span(0, 1)),
                ..QuantitySpans::default()
            },
        ),
        "1",
    )
    .unwrap();
    let filler = Circumstance::Quantity(cited_value(
        Value::Quantity(Box::new(quantity)),
        Citation::Span(span(0, 1)),
    ));
    parts.circumstances = vec![filler.clone(); 4096];
    let assertion = Assertion::new(parts.clone(), "1").unwrap();
    assert_eq!(assertion.text().len(), 4096);
    assert_eq!(assertion.circumstances().len(), 4096);

    let mut too_much_text = parts.clone();
    too_much_text.text = "x".repeat(4097).into();
    assert!(matches!(
        Assertion::new(too_much_text, "1"),
        Err(AssertionError::Limit {
            field: "assertion text",
            limit: 4096
        })
    ));
    parts.circumstances.push(filler);
    assert!(matches!(
        Assertion::new(parts, "1"),
        Err(AssertionError::Limit {
            field: "slot fillers",
            limit: 4096
        })
    ));
}

#[test]
fn assertion_open_predicate_checks_terms_and_citation() {
    let text = "é";
    let span = span(0, 2);
    let base_form = "é".repeat(128);
    let definition = "é".repeat(128);
    let build = |base_form: &str, definition: &str| {
        AssertionPredicate::new(
            base_form.into(),
            definition.into(),
            Some(text.into()),
            Some(span),
            "fr".into(),
            PredicateResolution::Open,
            text,
        )
    };
    let predicate = build(&base_form, &definition).unwrap();
    assert_eq!(predicate.base_form(), base_form);
    assert_eq!(predicate.definition(), definition);
    assert_eq!(predicate.text(), Some(text));
    assert_eq!(predicate.span(), Some(span));
    assert_eq!(predicate.lang(), "fr");
    assert_eq!(predicate.resolution(), PredicateResolution::Open);

    for (base_form, definition) in [
        (format!("{base_form}x"), definition.clone()),
        (base_form.clone(), format!("{definition}x")),
        (String::new(), definition.clone()),
        (" é".into(), definition),
        (base_form, "x\u{0000}y".into()),
    ] {
        assert!(build(&base_form, &definition).is_err());
    }
    assert!(matches!(
        AssertionPredicate::new(
            "state".into(),
            "describe a state".into(),
            None,
            Some(span),
            "fr".into(),
            PredicateResolution::Open,
            text,
        ),
        Err(ValueError::PredicateCitation)
    ));
}

#[test]
fn assertion_citation_byte_caps_are_inclusive() {
    const MAX_PREDICATE_SPAN_BYTES: usize = 256;
    const MAX_SLOT_SPAN_BYTES: usize = 1024;
    const MAX_QUANTITY_UNIT_BYTES: usize = 64;

    let text = "é".repeat(MAX_SLOT_SPAN_BYTES / 2) + "x";
    let size = |bytes: usize| span(0, bytes.try_into().unwrap());
    let mut parts = assertion_parts(&text);
    let predicate_span = size(MAX_PREDICATE_SPAN_BYTES);
    parts.predicate =
        Some(open_predicate(&text, predicate_span.slice(&text).unwrap(), predicate_span).unwrap());
    let subject_span = size(MAX_SLOT_SPAN_BYTES);
    let subject = Value::Literal(subject_span.slice(&text).unwrap().into());
    parts.roles = vec![Role::Subject(cited_value(
        subject.clone(),
        Citation::Span(subject_span),
    ))];
    let unit_span = size(MAX_QUANTITY_UNIT_BYTES);
    let quantity = Quantity::new(
        quantity_parts(
            "1",
            unit_span.slice(&text).unwrap(),
            QuantitySpans {
                value: Some(size(2)),
                unit: Some(unit_span),
                of: None,
            },
        ),
        &text,
    )
    .unwrap();
    parts.circumstances = vec![Circumstance::Quantity(cited_value(
        Value::Quantity(Box::new(quantity)),
        Citation::Span(unit_span),
    ))];
    Assertion::new(parts.clone(), &text).unwrap();

    assert!(matches!(
        open_predicate(&text, "x", size(MAX_PREDICATE_SPAN_BYTES + 1)),
        Err(ValueError::Limit {
            field: "predicate text",
            limit: MAX_PREDICATE_SPAN_BYTES
        })
    ));

    parts.roles = vec![Role::Subject(cited_value(
        subject,
        Citation::Span(size(MAX_SLOT_SPAN_BYTES + 1)),
    ))];
    assert!(matches!(
        Assertion::new(parts, &text),
        Err(AssertionError::SlotValue {
            slot: StructuralSlot::Subject,
            source: ValueError::Limit {
                field: "slot",
                limit: MAX_SLOT_SPAN_BYTES
            }
        })
    ));

    for (field, limit, spans) in [
        (
            "quantity unit",
            MAX_QUANTITY_UNIT_BYTES,
            QuantitySpans {
                unit: Some(size(MAX_QUANTITY_UNIT_BYTES + 1)),
                ..QuantitySpans::default()
            },
        ),
        (
            "quantity value",
            MAX_SLOT_SPAN_BYTES,
            QuantitySpans {
                value: Some(size(MAX_SLOT_SPAN_BYTES + 1)),
                ..QuantitySpans::default()
            },
        ),
        (
            "quantity referent",
            MAX_SLOT_SPAN_BYTES,
            QuantitySpans {
                of: Some(size(MAX_SLOT_SPAN_BYTES + 1)),
                ..QuantitySpans::default()
            },
        ),
    ] {
        let result = Quantity::new(quantity_parts("1", "m", spans), &text);
        assert!(
            matches!(
                result,
                Err(ValueError::Limit { field: actual_field, limit: actual_limit })
                    if actual_field == field && actual_limit == limit
            ),
            "{field}: {result:?}"
        );
    }
}

#[test]
fn assertion_preserves_structural_order_and_checks_cardinality_and_citations() {
    let text = "Ada reports that Bo saw a leak";
    let mut parts = assertion_parts(text);
    let content = Role::Content {
        value: cited_value(
            Value::Literal("Bo saw a leak".into()),
            Citation::Span(citation(text, "Bo saw a leak")),
        ),
        question: None,
    };
    let holder = cited_value(
        Value::Literal("Ada".into()),
        Citation::Span(citation(text, "Ada")),
    );
    parts.roles = vec![Role::Subject(holder), content.clone()];
    parts.attribution = vec![
        Attribution {
            agent: AttributionAgent::Literal("Bo".into()),
            basis: AttributionBasis::Observed,
            span: Some(citation(text, "Bo")),
        },
        Attribution {
            agent: AttributionAgent::Creator,
            basis: AttributionBasis::Reported,
            span: Some(citation(text, "Ada")),
        },
    ];
    let key = DerivationKey::new(
        MemoryId::pack(0, 1, 0),
        DerivationGeneration::new(1).unwrap(),
    )
    .unwrap();
    parts.links = vec![Link {
        kind: LinkKind::Supports,
        target: key.assertion_id(2),
    }];
    parts.nested = true;
    let assertion = Assertion::new(parts.clone(), text).unwrap();
    assert_eq!(assertion.roles(), parts.roles);
    assert_eq!(assertion.attribution(), parts.attribution);
    assert_eq!(assertion.links(), parts.links);
    assert!(assertion.nested());
    assert_eq!(assertion.fallback(), &Fallback::Open);

    let mut duplicate = parts.clone();
    duplicate.roles.push(content.clone());
    assert!(matches!(
        Assertion::new(duplicate, text),
        Err(AssertionError::SlotCardinality(StructuralSlot::Content))
    ));
    parts.roles = vec![Role::Subject(cited_value(
        Value::Entity {
            id: EntityId::from_bytes([1; 16]),
            text: Some("Ada".into()),
            open_type: None,
        },
        Citation::Creator,
    ))];
    assert!(matches!(
        Assertion::new(parts, text),
        Err(AssertionError::SlotValue {
            slot: StructuralSlot::Subject,
            source: ValueError::EntityMentionCitation
        })
    ));

    let mut parts = assertion_parts(text);
    parts.predicate = None;
    parts.roles = vec![content];
    parts.fallback = Fallback::Unstructured { created_at: None };
    let assertion = Assertion::new(parts, text).unwrap();
    assert_eq!(
        assertion.fallback(),
        &Fallback::Unstructured { created_at: None }
    );
    assert!(assertion.predicate().is_none());

    let mut parts = assertion_parts(text);
    let declared = PredicateResolution::Declared(brain_core::PredicateId::from(1));
    parts.predicate = Some(
        AssertionPredicate::new(
            "report".into(),
            "relay an observation".into(),
            Some("reports".into()),
            Some(citation(text, "reports")),
            "en".into(),
            declared,
            text,
        )
        .unwrap(),
    );
    assert!(matches!(
        Assertion::new(parts.clone(), text),
        Err(AssertionError::FallbackPredicate)
    ));
    parts.fallback = Fallback::Declared;
    let assertion = Assertion::new(parts, text).unwrap();
    assert_eq!(assertion.fallback(), &Fallback::Declared);
    assert_eq!(assertion.predicate().unwrap().resolution(), declared);
}

#[test]
fn assertion_kind_modality_and_recurrence_are_independent() {
    use Modality::{
        Actual, Counterfactual, Desired, Expected, Intended, Permitted, Possible, Required,
        Scheduled,
    };

    for kind in [AssertionKind::Event, AssertionKind::State] {
        for modality in [
            Actual,
            Possible,
            Expected,
            Intended,
            Scheduled,
            Desired,
            Required,
            Permitted,
            Counterfactual,
        ] {
            for recurrence in [Recurrence::Single, Recurrence::Recurring] {
                let mut parts = assertion_parts("x");
                parts.kind = kind;
                parts.modality = modality;
                parts.recurrence = recurrence;
                let assertion = Assertion::new(parts, "x").unwrap();
                assert_eq!(assertion.kind(), kind);
                assert_eq!(assertion.modality(), modality);
                assert_eq!(assertion.recurrence(), recurrence);
            }
        }
    }
}

/// A clock time stated without a date keeps its time of day as the value; it
/// has no single position on the timeline, so its bounds stay unresolved.
#[test]
fn undated_clock_times_keep_a_time_of_day_value_in_any_domain() {
    let undated = |text: &str, quote: &str, value: &str, precision, zone: Zone| {
        let time = AssertionTime::new(
            Some(quote.into()),
            Some(citation(text, quote)),
            Some(value.into()),
            precision,
            zone,
            false,
            None,
        )
        .unwrap_or_else(|error| panic!("{text}: {error}"));
        assert_eq!(time.value(), Some(value), "{text}");
        assert_eq!(time.precision(), precision, "{text}");
        let bounds = time.resolve(|_| None);
        assert_eq!(
            (bounds.start(), bounds.end()),
            (
                AssertionTimeBound::Unresolved,
                AssertionTimeBound::Unresolved
            ),
            "{text}"
        );
    };
    // Chat, clinical note, system log and sensor reading.
    undated(
        "Our team standup is at 9:30.",
        "9:30",
        "T09:30",
        TimePrecision::Minute,
        Zone::Floating,
    );
    undated(
        "Insulin is given at 07:30 each morning.",
        "07:30",
        "T07:30",
        TimePrecision::Minute,
        Zone::Floating,
    );
    undated(
        "cron: backup runs nightly 02:00-03:00 UTC",
        "02:00-03:00 UTC",
        "T02:00Z/T03:00Z",
        TimePrecision::Minute,
        Zone::Offset(ZoneOffset::UTC),
    );
    undated(
        "Probe T2 samples at 06:15:30.",
        "06:15:30",
        "T06:15:30",
        TimePrecision::Second,
        Zone::Floating,
    );

    let refused = |value: &str, zone: Zone| {
        AssertionTime::new(
            None,
            None,
            Some(value.into()),
            TimePrecision::Minute,
            zone,
            false,
            None,
        )
        .err()
    };
    assert_eq!(
        refused("T24:30", Zone::Floating),
        Some(AssertionTimeError::Value)
    );
    assert_eq!(
        refused("T9:30", Zone::Floating),
        Some(AssertionTimeError::Value)
    );
    assert_eq!(
        refused("T09:30+02:00", Zone::Floating),
        Some(AssertionTimeError::Zone),
        "a written offset needs matching zone evidence"
    );
    assert_eq!(
        refused(
            "T09:30+02:00",
            Zone::Offset(ZoneOffset::from_seconds(7200).unwrap())
        ),
        None
    );
}

fn said(seconds: i128) -> CreatedAt {
    CreatedAt::new(
        utc(seconds),
        TimePrecision::Minute,
        Some(Zone::Offset(ZoneOffset::UTC)),
    )
    .unwrap()
}

#[test]
fn reference_time_is_the_said_at_else_the_recorded_ingestion_time() {
    const INGESTED: u64 = 1_797_415_200_000_000_123;
    let ingested = IngestedAt::from_commit_clock(INGESTED);
    // Personal chat with no source time: every citation resolves against ingestion.
    let chat = "I paid the rent last month.";
    for source in [
        None,
        Some(SourceContext::new(source_parts(), chat).unwrap()),
    ] {
        let whole = ReferenceTime::of_memory(source.as_ref(), ingested);
        let cited =
            ReferenceTime::for_citation(source.as_ref(), ingested, citation(chat, "last month"))
                .unwrap();
        for reference in [whole, cited] {
            assert_eq!(reference.basis(), ReferenceBasis::IngestedAt);
            assert_eq!(
                reference.at().value(),
                TimePoint::Instant(i128::from(INGESTED))
            );
            assert_eq!(reference.at().precision(), TimePrecision::Nanos);
            assert_eq!(reference.at().zone(), None);
        }
    }

    // Email with a sent time: the said-at wins over ingestion.
    let email = "Call me next Monday.";
    let sent = said(1_775_120_400);
    let source = SourceContext::new(
        SourceContextParts {
            created_at: Some(sent.clone()),
            ..source_parts()
        },
        email,
    )
    .unwrap();
    let reference =
        ReferenceTime::for_citation(Some(&source), ingested, citation(email, "next Monday"))
            .unwrap();
    assert_eq!(reference.basis(), ReferenceBasis::SaidAt);
    assert_eq!(reference.at(), &sent);
}

#[test]
fn a_segment_said_at_governs_its_citations_and_conflicting_segments_give_no_reference() {
    let ingested = IngestedAt::from_commit_clock(1_797_415_200_000_000_000);
    // Legal filing quoting two testimonies taken on different days, with no filing time.
    let text = "Witness A: I saw it since Tuesday. Witness B: I left on Friday.";
    let first = citation(text, "Witness A: I saw it since Tuesday.");
    let second = citation(text, "Witness B: I left on Friday.");
    let whole = Span::new(0, u32::try_from(text.len()).unwrap()).unwrap();
    let filing = |segments| {
        SourceContext::new(
            SourceContextParts {
                segments,
                ..source_parts()
            },
            text,
        )
        .unwrap()
    };
    let source = filing(vec![
        SegmentSource::new(first, Some(said(1_775_120_400)), None),
        SegmentSource::new(second, Some(said(1_775_206_800)), None),
    ]);
    let reference = |source: &SourceContext, quote| {
        ReferenceTime::for_citation(Some(source), ingested, citation(text, quote))
    };
    let inside = reference(&source, "since Tuesday").unwrap();
    assert_eq!(inside.basis(), ReferenceBasis::SaidAt);
    assert_eq!(inside.at(), &said(1_775_120_400));
    assert_eq!(
        reference(&source, "on Friday").unwrap().at(),
        &said(1_775_206_800)
    );
    let outside = ReferenceTime::for_citation(Some(&source), ingested, whole).unwrap();
    assert_eq!(outside.basis(), ReferenceBasis::IngestedAt);

    let nested = filing(vec![
        SegmentSource::new(first, Some(said(1_775_120_400)), None),
        SegmentSource::new(whole, Some(said(1_775_293_200)), None),
    ]);
    assert_eq!(reference(&nested, "since Tuesday"), None);
    assert_eq!(
        reference(&nested, "on Friday").unwrap().at(),
        &said(1_775_293_200)
    );
}

#[test]
fn time_explanation_records_the_reference_basis() {
    // Sensor log and clinical note: the explanation names the clock the time resolved against.
    for basis in [ReferenceBasis::IngestedAt, ReferenceBasis::SaidAt] {
        let time = AssertionTime::new(
            Some("since Tuesday".into()),
            None,
            Some("2026-12-15/..".into()),
            TimePrecision::Day,
            Zone::Offset(ZoneOffset::UTC),
            false,
            None,
        )
        .unwrap()
        .with_explanation(
            "day".into(),
            Some("since the prior Tuesday".into()),
            Some(basis),
        )
        .unwrap();
        let explanation = time.explanation().unwrap();
        assert_eq!(explanation.reference, Some(basis));
        assert_eq!(explanation.precision, "day");
    }
}

fn uncited_time(value: &str) -> Result<AssertionTime, brain_core::nodes::AssertionTimeError> {
    AssertionTime::new(
        None,
        None,
        Some(value.into()),
        TimePrecision::Day,
        Zone::Floating,
        false,
        None,
    )
}

#[test]
fn a_date_stated_without_a_year_is_valid_and_stays_unresolved() {
    for value in [
        "XXXX-03-03",
        "XXXX-02-29",
        "XXXX-09",
        "XXXX-03-03T10:15",
        "XXXX-03-03~",
    ] {
        let time = uncited_time(value).unwrap_or_else(|error| panic!("{value}: {error}"));
        let bounds = time.resolve(|_| None);
        assert_eq!(bounds.start(), AssertionTimeBound::Unresolved, "{value}");
        assert_eq!(bounds.end(), AssertionTimeBound::Unresolved, "{value}");
    }
    for value in [
        "XXXX-02-30",
        "XXXX-13",
        "XXXX",
        "-XXXX-03-03",
        "XXXX-03-XX",
        "--03-03",
        "XXXX-03-03T25:00",
    ] {
        assert!(uncited_time(value).is_err(), "{value}");
    }
}

#[test]
fn a_yearless_date_takes_the_nearest_year_on_the_side_its_modality_allows() {
    use brain_core::nodes::{year_from_reference, YearSide};

    let civil = |year, month, day| {
        TimePoint::Civil(CivilDateTime::new(year, month, day, 12, 0, 0, 0).unwrap())
    };
    let reference = civil(2026, 6, 12);
    for (value, side, expected) in [
        // Contract signed on March 3, written in June: this year's March.
        ("XXXX-03-03", YearSide::NotAfter, Some("2026-03-03?")),
        // Clinical onset on August 14, written in June: last year's August.
        ("XXXX-08-14", YearSide::NotAfter, Some("2025-08-14?")),
        // Same day counts as not after and not before.
        ("XXXX-06-12", YearSide::NotAfter, Some("2026-06-12?")),
        ("XXXX-06-12", YearSide::NotBefore, Some("2026-06-12?")),
        // Scheduled party on May 2: next year's May.
        ("XXXX-05-02", YearSide::NotBefore, Some("2027-05-02?")),
        // A rule due in a month: the reference month qualifies.
        ("XXXX-06", YearSide::NotBefore, Some("2026-06?")),
        ("XXXX-07", YearSide::NotAfter, Some("2025-07?")),
        // Leap day: the nearest year that has one.
        ("XXXX-02-29", YearSide::NotAfter, Some("2024-02-29?")),
        ("XXXX-02-29", YearSide::NotBefore, Some("2028-02-29?")),
        // A clock and an approximation are kept; the year is marked inferred.
        (
            "XXXX-03-03T10:15",
            YearSide::NotAfter,
            Some("2026-03-03T10:15?"),
        ),
        ("XXXX-03-03~", YearSide::NotAfter, Some("2026-03-03%")),
        // A stated year and an interval are left alone.
        ("2026-03-03", YearSide::NotAfter, None),
        ("XXXX-03-01/XXXX-03-05", YearSide::NotAfter, None),
    ] {
        let dated = year_from_reference(value, reference, None, side);
        assert_eq!(dated.as_deref(), expected, "{value} {side:?}");
        if let Some(dated) = dated {
            assert!(uncited_time(&dated).is_ok(), "{dated}");
        }
    }
    // An instant reference is read in its offset: 2026-01-01T02:00+05:00 is still 2025 in UTC.
    let instant = TimePoint::Instant(1_767_214_800 * SECOND);
    let east = ZoneOffset::from_seconds(5 * 3600).unwrap();
    assert_eq!(
        year_from_reference("XXXX-12-31", instant, Some(east), YearSide::NotAfter).as_deref(),
        Some("2025-12-31?")
    );
    assert_eq!(
        year_from_reference("XXXX-12-31", instant, None, YearSide::NotAfter).as_deref(),
        Some("2025-12-31?")
    );
    assert_eq!(
        year_from_reference("XXXX-01-01", instant, Some(east), YearSide::NotAfter).as_deref(),
        Some("2026-01-01?")
    );
    assert_eq!(
        year_from_reference("XXXX-01-01", instant, None, YearSide::NotAfter).as_deref(),
        Some("2025-01-01?")
    );
    assert_eq!(
        YearSide::for_modality(Modality::Actual),
        Some(YearSide::NotAfter)
    );
    assert_eq!(
        YearSide::for_modality(Modality::Scheduled),
        Some(YearSide::NotBefore)
    );
    assert_eq!(YearSide::for_modality(Modality::Possible), None);
}

#[test]
fn an_unplaced_day_is_valid_and_stays_unresolved_without_a_reference() {
    // Ward rota "physio on Tuesday", lease "rent due on the 15th", maintenance "Friday at
    // 10:00", payroll "around the 1st": one day in some week or month, never bounded.
    for value in [
        "XXXX-WXX-2",
        "XXXX-WXX-7",
        "XXXX-WXX-5T10:00",
        "XXXX-WXX-5?",
        "XXXX-WXX-5~",
        "XXXX-XX-15",
        "XXXX-XX-31",
        "XXXX-XX-15T09:30",
        "XXXX-XX-01~",
    ] {
        let time = uncited_time(value).unwrap_or_else(|error| panic!("{value}: {error}"));
        let bounds = time.resolve(|_| None);
        assert_eq!(bounds.start(), AssertionTimeBound::Unresolved, "{value}");
        assert_eq!(bounds.end(), AssertionTimeBound::Unresolved, "{value}");
    }
}

/// Values that look like an unplaced day but state a week, a sign, or a weekday or day of the
/// month no calendar has.
const NOT_UNPLACED_DAYS: [&str; 12] = [
    "XXXX-W05-2",
    "XXXX-WXX-0",
    "XXXX-WXX-8",
    "XXXX-WXX-55",
    "XXXX-wXX-2",
    "XXXX-WX-2",
    "-XXXX-WXX-2",
    "XXXX-XX-00",
    "XXXX-XX-32",
    "XXXX-XX-5",
    "XXXX-WXX-5T25:00",
    "XXXX-XX-15T10:61",
];

#[test]
fn a_stated_week_a_sign_or_a_day_no_calendar_has_is_no_unplaced_day() {
    for value in NOT_UNPLACED_DAYS {
        assert!(uncited_time(value).is_err(), "{value}");
    }
}

#[test]
fn a_weekday_keeps_its_clock_and_qualifier_when_dated_on_its_modality_side() {
    use brain_core::nodes::{weekday_from_reference, year_from_reference, YearSide};

    // Written Friday 2026-12-18 at noon.
    let reference = TimePoint::Civil(CivilDateTime::new(2026, 12, 18, 12, 0, 0, 0).unwrap());
    for (value, side, expected) in [
        // Maintenance log "the pump was serviced on Friday at 10:00": the Friday before.
        ("XXXX-WXX-5T10:00", YearSide::NotAfter, "2026-12-11T10:00"),
        // Clinical note "she fell on Friday, I think".
        ("XXXX-WXX-5?", YearSide::NotAfter, "2026-12-11?"),
        ("XXXX-WXX-5T10:00~", YearSide::NotAfter, "2026-12-11T10:00~"),
        // Logistics "the truck is booked for Monday at 07:30": the coming Monday.
        ("XXXX-WXX-1T07:30", YearSide::NotBefore, "2026-12-21T07:30"),
        ("XXXX-WXX-1%", YearSide::NotBefore, "2026-12-21%"),
    ] {
        let dated = weekday_from_reference(value, reference, None, side);
        assert_eq!(dated.as_deref(), Some(expected), "{value} {side:?}");
        assert!(uncited_time(expected).is_ok(), "{expected}");
        assert_eq!(year_from_reference(value, reference, None, side), None);
    }
    // The yearless equivalent carries its clock and qualifier the same way.
    assert_eq!(
        year_from_reference("XXXX-12-11T10:00", reference, None, YearSide::NotAfter).as_deref(),
        Some("2026-12-11T10:00?")
    );
    // A day of the month and anything that is not an unplaced day is never dated.
    for value in NOT_UNPLACED_DAYS
        .iter()
        .copied()
        .chain(["XXXX-XX-15", "XXXX-03-03"])
    {
        assert_eq!(
            weekday_from_reference(value, reference, None, YearSide::NotAfter),
            None,
            "{value}"
        );
    }
}

#[test]
fn every_reader_of_an_unplaced_day_agrees_on_what_is_one() {
    use brain_core::nodes::{weekday_from_reference, year_from_reference, YearSide};
    use brain_core::time::{RecurrenceRule, UnplacedDate, UnplacedTime};

    let reference = TimePoint::Civil(CivilDateTime::new(2026, 12, 18, 12, 0, 0, 0).unwrap());
    // (value, the rule it repeats by, whether a weekday reference reads it, whether a
    // yearless reference reads it).
    for (value, rule, weekday, yearless) in [
        ("XXXX-WXX-2", Some("FREQ=WEEKLY;BYDAY=TU"), true, false),
        (
            "XXXX-WXX-5T10:00",
            Some("FREQ=WEEKLY;BYDAY=FR"),
            true,
            false,
        ),
        ("XXXX-WXX-5?", Some("FREQ=WEEKLY;BYDAY=FR"), true, false),
        (
            "XXXX-XX-15",
            Some("FREQ=MONTHLY;BYMONTHDAY=15"),
            false,
            false,
        ),
        (
            "XXXX-XX-15T09:30~",
            Some("FREQ=MONTHLY;BYMONTHDAY=15"),
            false,
            false,
        ),
        (
            "XXXX-03-03",
            Some("FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3"),
            false,
            true,
        ),
        (
            "XXXX-03-03T10:15%",
            Some("FREQ=YEARLY;BYMONTH=3;BYMONTHDAY=3"),
            false,
            true,
        ),
        ("XXXX-03", Some("FREQ=YEARLY;BYMONTH=3"), false, true),
        ("XXXX-W05-2", None, false, false),
        ("XXXX-WXX-0", None, false, false),
        ("XXXX-WXX-8", None, false, false),
        ("XXXX-wXX-2", None, false, false),
        ("XXXX-WX-2", None, false, false),
        ("-XXXX-WXX-2", None, false, false),
        ("XXXX-XX-00", None, false, false),
        ("XXXX-XX-32", None, false, false),
        ("XXXX-02-30", None, false, false),
        ("XXXX-03T10:00", None, false, false),
        ("XXXX-WXX-5T25:00", None, false, false),
        ("XXXX-03-03T10:61", None, false, false),
        ("2026-12-15", None, false, false),
    ] {
        let parsed = UnplacedTime::parse(value);
        assert_eq!(parsed.is_some(), rule.is_some(), "{value}");
        assert_eq!(
            RecurrenceRule::from_unspecified(value)
                .map(|rule| rule.to_string())
                .as_deref(),
            rule,
            "{value}"
        );
        assert_eq!(
            weekday_from_reference(value, reference, None, YearSide::NotAfter).is_some(),
            weekday,
            "{value}"
        );
        assert_eq!(
            parsed.is_some_and(|time| matches!(time.date(), UnplacedDate::Weekday(_))),
            weekday,
            "{value}"
        );
        assert_eq!(
            year_from_reference(value, reference, None, YearSide::NotAfter).is_some(),
            yearless,
            "{value}"
        );
        // An unplaced day is an assertion time that is never bounded; a single value every
        // reader refuses is no assertion time either.
        let time = uncited_time(value);
        match rule {
            Some(_) => assert_eq!(
                time.unwrap().resolve(|_| None).start(),
                AssertionTimeBound::Unresolved,
                "{value}"
            ),
            None if value.starts_with('X') || value.starts_with('-') => {
                assert!(time.is_err(), "{value}");
            }
            None => {}
        }
    }
}

/// A state dated only by a calendar period ("as of today", "in March") holds
/// from that period on; its validity ends only where the expression states an
/// end: an interval with a dated end, or an anchor that bounds it from above.
#[test]
fn a_period_alone_never_states_when_a_state_ends() {
    let value = |value: &str| {
        AssertionTime::new(
            None,
            None,
            Some(value.into()),
            TimePrecision::Day,
            Zone::Offset(ZoneOffset::UTC),
            false,
            None,
        )
        .unwrap()
    };
    // Sensor log "As of today T-12 reads 36.1 C", clinical note "In March the
    // patient took 5 mg", contract "As of 2024-01-01 the rent is $1,920".
    for period in [
        "2026-12-16",
        "2025-03",
        "2024-01-01T09:00:00Z",
        "2024-01-01/..",
    ] {
        assert!(!value(period).states_end(), "{period}");
    }
    // Lease "from 2024-01-01 to 2024-12-31", shift "until 2024-03-05".
    for interval in ["2024-01-01/2024-12-31", "../2024-03-05"] {
        assert!(value(interval).states_end(), "{interval}");
    }

    let key = DerivationKey::new(
        MemoryId::pack(0, 1, 0),
        DerivationGeneration::new(1).unwrap(),
    )
    .unwrap();
    let anchored = |relation, offset: Option<&str>| {
        let anchor = brain_core::nodes::TimeAnchor::new(
            key.assertion_id(1),
            relation,
            offset.map(|offset| brain_core::nodes::AnchorOffset::Exact(offset.into())),
        )
        .unwrap();
        AssertionTime::new(
            None,
            None,
            None,
            TimePrecision::Day,
            Zone::Offset(ZoneOffset::UTC),
            false,
            Some(anchor),
        )
        .unwrap()
        .states_end()
    };
    use brain_core::nodes::AnchorRelation::{After, Before, During, Ends, Starts, Until};
    // "On warfarin until surgery", "the lease ends with the sale", "lived in
    // Rome before the move", "acting manager during the leave".
    for relation in [Until, Ends, Before, During] {
        assert!(anchored(relation, None), "{relation:?}");
    }
    // "Read-only since the migration", "on call from the release", "two days
    // before the trip", "three weeks into the leave" place, never end.
    for (relation, offset) in [
        (After, None),
        (Starts, None),
        (Before, Some("P2D")),
        (During, Some("P3W")),
    ] {
        assert!(!anchored(relation, offset), "{relation:?} {offset:?}");
    }
}

#[test]
fn a_repeating_time_names_no_single_calendar_day() {
    use brain_core::time::RecurrenceRule;
    let time = |value: Option<&str>| {
        AssertionTime::new(
            None,
            None,
            value.map(Into::into),
            TimePrecision::Day,
            Zone::Floating,
            false,
            None,
        )
        .unwrap()
    };
    let monthly = || RecurrenceRule::parse("FREQ=MONTHLY;BYDAY=1MO").unwrap();
    // Team calendar "the first Monday of each month" dated to the day it was
    // written, a ward rota dated to one Tuesday, a lease to one due date.
    for point in [
        "2026-12-21",
        "2026-12-21T10:00",
        "XXXX-03-03",
        "XXXX-WXX-2",
        "2026-12-21?",
    ] {
        assert_eq!(
            time(Some(point)).with_rule(monthly()).unwrap_err(),
            AssertionTimeError::RecurringPoint,
            "{point}"
        );
    }
    // No value, a time of day, a coarser unit or the period the rule holds
    // over: the repeating time resolves to no single day.
    for value in [None, Some("T09:30"), Some("2026-12"), Some("2027-01-04/..")] {
        let repeating = time(value).with_rule(monthly()).unwrap();
        assert_eq!(
            repeating.rule().map(ToString::to_string).as_deref(),
            Some("FREQ=MONTHLY;BYDAY=1MO"),
            "{value:?}"
        );
        if value.is_none() {
            assert_eq!(
                repeating.resolve(|_| None).start(),
                AssertionTimeBound::Unresolved
            );
        }
    }
}
