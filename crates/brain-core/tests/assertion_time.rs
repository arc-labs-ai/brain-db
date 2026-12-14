use std::num::NonZeroU32;

use brain_core::ids::{EntityId, MemoryId};
use brain_core::nodes::assertion::{
    Assertion, AssertionError, AssertionLiteral, AssertionParts, AssertionTime, EntityProvenance,
    FactText, FactType, Modality, Polarity, Predicate, Quantity, SlotCitation, SlotRole, SlotValue,
    Slots, SourceRole, MAX_FACT_TEXT_SPANS, MAX_PREDICATE_SPAN_BYTES, MAX_QUANTITIES,
    MAX_QUANTITY_UNIT_BYTES, MAX_SLOT_SPAN_BYTES,
};
use brain_core::nodes::source_context::{Locale, SourceContext};
use brain_core::time::{
    resolve, resolve_absolute, resolve_in_calendar, Alignment, AnchorFailure, Bound, CivilDateTime,
    Direction, EventTime, Hemisphere, PartOfDay, RelativeAnchor, RelativeTimeAnchor, Season,
    SourceTime, Span, SpanError, TimeAnchor, TimeError, TimeExpression, TimeExtent, TimeInterval,
    TimePoint, TimePrecision, TimeUnit, UnknownTimeReason, ZoneOffset,
};

const NO_EXPRESSION: EventTime = EventTime::Unknown(UnknownTimeReason::NoExpression);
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

fn said_at_utc(seconds: i128) -> SourceTime {
    SourceTime::Instant {
        nanos: seconds * SECOND,
        precision: TimePrecision::Minute,
        zone: Some(ZoneOffset::UTC),
    }
}

fn from_said_at(
    quote: Span,
    offset: i32,
    unit: TimeUnit,
    align: Alignment,
    direction: Direction,
) -> TimeExpression {
    TimeExpression::relative(
        RelativeAnchor::SaidAt,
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

fn assert_observed_on(row: &str, said_at: &SourceTime, midnight_utc: i128) {
    let TimePoint::Instant(nanos) = said_at.point() else {
        panic!("{row} uses an instant source clock");
    };
    assert!(
        (midnight_utc * SECOND..(midnight_utc + 86_400) * SECOND).contains(&nanos),
        "{row} source clock falls on the authored observation date"
    );
    let time = AssertionTime::new(EventTime::observed_as_of(Some(said_at)), None).unwrap();
    assert_eq!(time.event_time(), &EventTime::ObservedAt, "{row}");
    assert_eq!(time.validity(), None, "{row}");
}

#[test]
fn f01_a1_this_morning() {
    let quote = citation(
        "Ran 5 km in 27 minutes this morning along the Charles River trail.",
        "this morning",
    );
    let said_at = said_at_utc(1_741_076_100);
    let expression = from_said_at(
        quote,
        0,
        TimeUnit::Day,
        Alignment::PartOfDay(PartOfDay::Morning),
        Direction::Within,
    );

    // The morning of 2025-03-04 is [06:00, 12:00) UTC.
    assert_eq!(
        resolve(&expression, &said_at, None),
        utc_range(
            1_741_068_000,
            1_741_089_600,
            TimePrecision::PartOfDay,
            quote,
            TimeAnchor::SaidAt,
            false
        ),
    );
}

#[test]
fn f02_a1_arrival_and_a2_observed_damage() {
    let quote = citation(
        "My order #A-7731 arrived yesterday but the blender lid was cracked.",
        "yesterday",
    );
    let said_at = said_at_utc(1_732_111_320);
    let expression = from_said_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);

    // The arrival day is 2024-11-19 UTC. The damage was observed on 2024-11-20.
    assert_eq!(
        resolve(&expression, &said_at, None),
        utc_range(
            1_731_974_400,
            1_732_060_800,
            TimePrecision::Day,
            quote,
            TimeAnchor::SaidAt,
            false
        ),
        "F02/A1"
    );
    assert_observed_on("F02/A2", &said_at, 1_732_060_800);
}

#[test]
fn f03_a1_deploy_a2_validity_and_a3_approximate_rollback() {
    let text = "The payments-api deploy at 02:10 UTC rolled out v4.2, and checkout error rates rose to 7% until Marco rolled it back about forty minutes later.";
    let said_at = said_at_utc(1_749_721_200);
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
    let rollback = resolve(&rollback_expression, &said_at, Some(deploy_anchor));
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
    let time = AssertionTime::new(
        NO_EXPRESSION,
        Some(deploy_anchor.between(rollback_anchor, validity_quote)),
    )
    .unwrap();
    assert_eq!(time.event_time(), &NO_EXPRESSION, "F03/A2 event axis");
    assert_eq!(
        time.validity(),
        Some(&utc_range(
            1_749_694_200,
            1_749_696_600,
            TimePrecision::Minute,
            validity_quote,
            TimeAnchor::BetweenAssertions { start: 1, end: 3 },
            true,
        )),
        "F03/A2 validity ends at the approximate rollback start"
    );
}

#[test]
fn f04_a1_two_weeks_ending_at_said_at_and_a2_observation() {
    let quote = citation(
        "Patient Jorge Ruiz reports chest tightness for the past two weeks, worse when climbing stairs; denies fever.",
        "for the past two weeks",
    );
    let said_at = said_at_utc(1_738_578_600);
    let expression = TimeExpression::relative(
        RelativeAnchor::SaidAt,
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
        resolve(&expression, &said_at, None),
        utc_range(
            1_737_369_000,
            1_738_578_600,
            TimePrecision::Day,
            quote,
            TimeAnchor::SaidAt,
            false
        ),
        "F04/A1"
    );
    assert_observed_on("F04/A2", &said_at, 1_738_540_800);
}

#[test]
fn f05_a1_and_a2_share_an_open_validity_start() {
    let text = "Rent for unit 4B goes up from $1,850 to $1,920 starting October 1st, and the parking spot is no longer included.";
    let quote = citation(text, "starting October 1st");
    let said_at = said_at_utc(1_725_037_200);
    // 2024-10-01 is 32 days after the source's 2024-08-30 local date.
    let expression = from_said_at(quote, 32, TimeUnit::Day, Alignment::None, Direction::Future);
    let expected = resolved(
        Bound::Closed(utc(1_727_740_800)),
        Bound::Open,
        TimePrecision::Day,
        quote,
        TimeAnchor::SaidAt,
        false,
    );

    let validity = resolve(&expression, &said_at, None).valid_from();
    for (row, clause, predicate) in [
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
        let mut input = AssertionInput::new(text);
        input.evidence = vec![citation(text, clause), quote];
        input.predicate = Predicate::open("state", "state", citation(text, predicate)).unwrap();
        input.time = AssertionTime::new(NO_EXPRESSION, Some(validity)).unwrap();
        let assertion = input.build().unwrap();
        assert_eq!(
            assertion.time().event_time(),
            &NO_EXPRESSION,
            "{row} event axis"
        );
        assert_eq!(
            assertion.time().validity(),
            Some(&expected),
            "{row} validity axis"
        );
    }
}

#[test]
fn f06_a1_undated_rule_and_a2_missing_agreement_start() {
    let text = "Either party may terminate this Agreement on 60 days' written notice, except that Supplier may not terminate during the first contract year.";
    let said_at = said_at_utc(1_684_108_800);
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
        resolve(&expression, &said_at, None),
        ABSENT_ANCHOR,
        "F06/A2 requires the agreement start"
    );
    assert_eq!(
        expression.quote().slice(text).unwrap(),
        "during the first contract year"
    );
}

#[test]
fn f07_a1_previous_friday_and_a2_a3_undated_future() {
    let quote = citation(
        "Ana turned down our offer last Friday — she's going with Stripe instead, but said she'd reconsider if we could match the remote policy.",
        "last Friday",
    );
    let said_at = said_at_utc(1_737_127_200);
    let expression = from_said_at(
        quote,
        1,
        TimeUnit::Week,
        Alignment::Weekday(5),
        Direction::Past,
    );

    // From Friday 2025-01-17 the previous Friday is 2025-01-10 UTC.
    assert_eq!(
        resolve(&expression, &said_at, None),
        utc_range(
            1_736_467_200,
            1_736_553_600,
            TimePrecision::Day,
            quote,
            TimeAnchor::SaidAt,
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
fn f08_a1_noon_a2_undated_and_a3_tomorrow() {
    let text = "Truck 12 left the Memphis depot at noon with 18 pallets; 3 of them were for Acme and will be dropped at their Dallas warehouse tomorrow.";
    let said_at = said_at_utc(1_733_157_000);
    let noon = citation(text, "at noon");
    let tomorrow = citation(text, "tomorrow");

    // Noon on 2024-12-02 is four hour buckets before the 16:30 UTC source clock.
    let departure = from_said_at(noon, 4, TimeUnit::Hour, Alignment::None, Direction::Past);
    assert_eq!(
        resolve(&departure, &said_at, None),
        utc_range(
            1_733_140_800,
            1_733_144_400,
            TimePrecision::Hour,
            noon,
            TimeAnchor::SaidAt,
            false
        ),
        "F08/A1"
    );
    assert_undated("F08/A2", "3 of them were for Acme");

    let delivery = from_said_at(
        tomorrow,
        1,
        TimeUnit::Day,
        Alignment::None,
        Direction::Future,
    );
    assert_eq!(
        resolve(&delivery, &said_at, None),
        utc_range(
            1_733_184_000,
            1_733_270_400,
            TimePrecision::Day,
            tomorrow,
            TimeAnchor::SaidAt,
            false
        ),
        "F08/A3 on 2024-12-03 UTC"
    );
}

#[test]
fn f09_a1_a2_shared_season_and_a3_ordered_after_a4_surgery() {
    let text = "My brother told me Dad didn't actually sell the cabin in Tahoe last spring like we thought — he only listed it, and pulled the listing after Mom's surgery in June.";
    let said_at = said_at_utc(1_694_288_700);
    let spring_quote = citation(text, "last spring");
    let spring = from_said_at(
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
        TimeAnchor::SaidAt,
        false,
    );
    let northern = source_hemisphere(Some("en-US"));
    for row in ["F09/A1", "F09/A2"] {
        assert_eq!(
            resolve_in_calendar(&spring, Some(&said_at), None, northern),
            expected_spring,
            "{row} refers to [2023-03-01, 2023-06-01) UTC"
        );
    }
    assert_eq!(
        resolve(&spring, &said_at, None),
        EventTime::Unknown(UnknownTimeReason::Ambiguous),
        "F09's date and UTC offset do not supply a hemisphere"
    );

    let june_quote = citation(text, "in June");
    let june = from_said_at(
        june_quote,
        0,
        TimeUnit::Year,
        Alignment::Month(6),
        Direction::Within,
    );
    let surgery = resolve(&june, &said_at, None);
    assert_eq!(
        surgery,
        utc_range(
            1_685_577_600,
            1_688_169_600,
            TimePrecision::Month,
            june_quote,
            TimeAnchor::SaidAt,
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
        resolve(&finer_relative, &said_at, Some(surgery_anchor)),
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
fn f10_a1_a2_observations_and_a3_next_iso_week() {
    let quote = citation(
        "Batch 7 of the catalyst lost about 40% activity after two freeze–thaw cycles, unlike batch 5, which held steady; if this holds for batch 8 we'll switch storage to −80 °C next week.",
        "next week",
    );
    let said_at = said_at_utc(1_745_327_100);
    assert_observed_on("F10/A1", &said_at, 1_745_280_000);
    assert_observed_on("F10/A2", &said_at, 1_745_280_000);
    let expression = from_said_at(quote, 1, TimeUnit::Week, Alignment::None, Direction::Future);
    assert_eq!(
        resolve(&expression, &said_at, None),
        utc_range(
            1_745_798_400,
            1_746_403_200,
            TimePrecision::Week,
            quote,
            TimeAnchor::SaidAt,
            false
        ),
        "F10/A3 runs from Monday 2025-04-28 to Monday 2025-05-05 UTC"
    );
}

#[test]
fn d29_6_preserves_civil_source_minute_and_a_prior_civil_day() {
    let text = "Wow Joanna, that must have been so exciting! It's incredible when you get those moments of joy. Anyway, I took my turtles to the beach in Tampa yesterday! They always bring me peace in the craziness of life.";
    let said_at = SourceTime::Civil {
        dt: civil(2022, 11, 11, 0, 6),
        precision: TimePrecision::Minute,
    };
    let source = SourceContext::new(Some(said_at), None, None, None, None, vec![]).unwrap();
    let clock = source.said_at().unwrap();
    assert_eq!(
        clock, &said_at,
        "D29:6 source clock is civil 2022-11-11 00:06"
    );
    let quote = citation(text, "yesterday");
    let expression = from_said_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);
    assert_eq!(
        resolve(&expression, clock, None),
        resolved(
            Bound::Closed(TimePoint::Civil(civil(2022, 11, 10, 0, 0))),
            Bound::Closed(TimePoint::Civil(civil(2022, 11, 11, 0, 0))),
            TimePrecision::Day,
            quote,
            TimeAnchor::SaidAt,
            false,
        ),
        "D29:6/E1 describes the previous civil day"
    );
    assert_undated("D29:6/S1", "They always bring me peace");
    assert_undated("D29:6/R1", "my turtles");
    assert_undated("D29:6/X1 (optional)", "that must have been so exciting");
}

fn source_hemisphere(locale: Option<&str>) -> Option<Hemisphere> {
    let locale = locale.map(|tag| Locale::new(tag.to_owned()).unwrap());
    let source = SourceContext::new(None, locale, None, None, None, vec![]).unwrap();
    source
        .locale()
        .and_then(Locale::region)
        .and_then(Hemisphere::from_region)
}

#[test]
fn locale_season_requires_unambiguous_hemisphere() {
    let quote = span(0, 1);
    let said_at = SourceTime::Civil {
        dt: civil(2025, 1, 15, 12, 0),
        precision: TimePrecision::Minute,
    };
    let spring = from_said_at(
        quote,
        1,
        TimeUnit::Year,
        Alignment::Season(Season::Spring),
        Direction::Past,
    );
    assert_eq!(source_hemisphere(Some("en-US")), Some(Hemisphere::Northern));
    assert_eq!(source_hemisphere(Some("en-AU")), Some(Hemisphere::Southern));

    for (locale, start_month, end_month) in [("en-US", 3, 6), ("en-AU", 9, 12)] {
        let expected = resolved(
            Bound::Closed(TimePoint::Civil(civil(2024, start_month, 1, 0, 0))),
            Bound::Closed(TimePoint::Civil(civil(2024, end_month, 1, 0, 0))),
            TimePrecision::Season,
            quote,
            TimeAnchor::SaidAt,
            false,
        );
        assert_eq!(
            resolve_in_calendar(
                &spring,
                Some(&said_at),
                None,
                source_hemisphere(Some(locale))
            ),
            expected,
            "{locale}"
        );
    }
    for locale in [Some("es-EC"), Some("en"), Some("es-419"), None] {
        assert_eq!(
            resolve_in_calendar(&spring, Some(&said_at), None, source_hemisphere(locale)),
            EventTime::Unknown(UnknownTimeReason::Ambiguous),
            "{locale:?}"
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

        let said_at = SourceTime::Civil {
            dt: point,
            precision: TimePrecision::Minute,
        };
        let aligned = from_said_at(
            quote,
            0,
            TimeUnit::Day,
            Alignment::PartOfDay(part),
            Direction::Within,
        );
        assert_eq!(
            resolve(&aligned, &said_at, None),
            resolved(
                start,
                end,
                TimePrecision::PartOfDay,
                quote,
                TimeAnchor::SaidAt,
                false
            ),
            "{point:?} aligned to {part:?}"
        );
    }
}

#[test]
fn time_unanchored_relative_is_unknown() {
    let quote = span(0, 1);
    let said_at = said_at_utc(1_738_578_600);
    let relative = from_said_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);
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
        said_at.point(),
        TimePrecision::Day,
        quote,
    ));
    let other = RelativeTimeAnchor::new(8, other_time, Some(ZoneOffset::UTC)).unwrap();
    assert_eq!(resolve(&relative_to, &said_at, None), ABSENT_ANCHOR);
    assert_eq!(resolve(&relative_to, &said_at, Some(other)), ABSENT_ANCHOR);
    assert_eq!(EventTime::observed_as_of(None), ABSENT_ANCHOR);
}

#[test]
fn time_unparseable_never_defaults_to_said_at() {
    let quote = span(0, 1);
    let said_at = said_at_utc(1_738_578_600);
    assert!(serde_json::from_value::<TimeExpression>(serde_json::json!("記録")).is_err());
    let relative = from_said_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Past);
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
        resolve(&unsupported, &said_at, None),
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
                RelativeAnchor::SaidAt,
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
        RelativeTimeAnchor::new(1, NO_EXPRESSION, None),
        Err(TimeError::UnusableAssertionAnchor)
    );
}

#[test]
fn time_local_calendar_needs_an_explicit_offset() {
    let quote = span(0, 1);
    let expression = from_said_at(quote, 1, TimeUnit::Day, Alignment::None, Direction::Future);
    let said_at = SourceTime::Instant {
        nanos: 23 * 3600 * SECOND,
        precision: TimePrecision::Hour,
        zone: None,
    };
    assert_eq!(
        resolve(&expression, &said_at, None),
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
            TimeAnchor::SaidAt,
            false
        )
    );
    let absolute = TimeExpression::absolute(said_at.point(), TimePrecision::Hour, quote);
    assert_eq!(
        resolve(&absolute, &said_at, None),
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
    let time = AssertionTime::new(NO_EXPRESSION, Some(expiry)).unwrap();
    assert_eq!(
        time.validity(),
        Some(&resolved(
            Bound::Open,
            Bound::Closed(TimePoint::Civil(civil(2024, 3, 1, 0, 0))),
            TimePrecision::Month,
            quote,
            TimeAnchor::Absolute,
            false,
        ))
    );
    assert!(matches!(
        AssertionTime::new(NO_EXPRESSION, Some(EventTime::ObservedAt)),
        Err(AssertionError::ObservedValidity)
    ));
    assert_eq!(ABSENT_ANCHOR.valid_from(), ABSENT_ANCHOR);
    assert_eq!(ABSENT_ANCHOR.valid_until(), ABSENT_ANCHOR);
}

struct AssertionInput<'a> {
    text: &'a str,
    evidence: Vec<Span>,
    reporter: Option<SlotValue>,
    predicate: Predicate,
    fact_type: FactType,
    modality: Modality,
    slots: Slots,
    time: AssertionTime,
}

impl<'a> AssertionInput<'a> {
    fn new(text: &'a str) -> Self {
        let evidence = span(0, text.len().try_into().unwrap());
        let first_character = span(
            0,
            text.chars().next().unwrap().len_utf8().try_into().unwrap(),
        );
        Self {
            text,
            evidence: vec![evidence],
            reporter: None,
            predicate: Predicate::open("state", "state", first_character).unwrap(),
            fact_type: FactType::State,
            modality: Modality::Actual,
            slots: Slots::default(),
            time: AssertionTime::new(NO_EXPRESSION, None).unwrap(),
        }
    }

    fn build(self) -> Result<Assertion, AssertionError> {
        Assertion::new(
            AssertionParts {
                memory_id: MemoryId::pack(0, 1, 0),
                local_id: 0,
                fact_text: FactText::new(self.evidence)?,
                reporter: self.reporter,
                predicate: self.predicate,
                fact_type: self.fact_type,
                slots: self.slots,
                polarity: Polarity::Affirmed,
                modality: self.modality,
                time: self.time,
            },
            self.text,
        )
    }
}

fn assert_undated(row: &str, text: &str) {
    let assertion = AssertionInput::new(text).build().unwrap();
    assert_eq!(assertion.time().event_time(), &NO_EXPRESSION, "{row}");
    assert_eq!(assertion.time().validity(), None, "{row}");
}

fn assert_citation_error(result: Result<Assertion, AssertionError>, field: &str, bad: Span) {
    assert!(
        matches!(
            result,
            Err(AssertionError::Citation {
                field: actual_field, span: actual,
                error: SpanError::InvalidSourceRange { start, end },
            }) if actual_field == field && actual == bad && start == bad.start() && end == bad.end()
        ),
        "{field}: {result:?}"
    );
}

#[test]
fn assertion_rejects_out_of_bounds_span() {
    let text = "診";
    let bad = span(0, 4);
    let mut input = AssertionInput::new(text);
    input.evidence = vec![bad];
    assert_citation_error(input.build(), "fact text", bad);

    let assertion = AssertionInput::new("診断").build().unwrap();
    let decoded: Assertion =
        serde_json::from_str(&serde_json::to_string(&assertion).unwrap()).unwrap();
    decoded.validate_for_text("診断").unwrap();
    let Err(AssertionError::Citation {
        field: "fact text",
        span: original,
        ..
    }) = decoded.validate_for_text(text)
    else {
        panic!("decoded evidence must be checked against the current utterance");
    };
    assert_eq!(original, span(0, 6));
}

#[test]
fn assertion_rejects_split_utf8_citations() {
    let text = "é界";
    let whole = AssertionInput::new(text);
    assert_eq!(whole.evidence[0].slice(text).unwrap(), text);

    for bad in [span(0, 1), span(1, 2)] {
        let mut input = AssertionInput::new(text);
        input.evidence = vec![bad];
        assert_citation_error(input.build(), "fact text", bad);

        let mut input = AssertionInput::new(text);
        input.predicate = Predicate::open("state", "state", bad).unwrap();
        assert_citation_error(input.build(), "predicate surface", bad);

        let mut input = AssertionInput::new(text);
        input.reporter = Some(SlotValue::Unresolved { span: bad });
        assert_citation_error(input.build(), "reporter", bad);

        for value in [
            SlotValue::Entity {
                id: EntityId::from_bytes([0; 16]),
                provenance: EntityProvenance::Span(bad),
            },
            SlotValue::Literal {
                value: AssertionLiteral::Text,
                citation: SlotCitation::Span(bad),
            },
            SlotValue::Unresolved { span: bad },
        ] {
            let mut input = AssertionInput::new(text);
            input.slots = Slots::new(vec![(SlotRole::new(0), value)], vec![]).unwrap();
            assert_citation_error(input.build(), "slot", bad);
        }

        let good = span(0, 2);
        for (field, amount, unit, of) in [
            ("quantity amount", bad, good, good),
            ("quantity unit", good, bad, good),
            ("quantity referent", good, good, bad),
        ] {
            let quantity = Quantity::new(1.0, amount, Some(unit), Some(of), false).unwrap();
            let mut input = AssertionInput::new(text);
            input.slots = Slots::new(vec![], vec![quantity]).unwrap();
            assert_citation_error(input.build(), field, bad);
        }

        let timed = resolve_absolute(&TimeExpression::absolute(
            utc(0),
            TimePrecision::Minute,
            bad,
        ));
        let mut input = AssertionInput::new(text);
        input.time = AssertionTime::new(timed, None).unwrap();
        assert_citation_error(input.build(), "event time", bad);

        let mut input = AssertionInput::new(text);
        input.time = AssertionTime::new(NO_EXPRESSION, Some(timed.valid_from())).unwrap();
        assert_citation_error(input.build(), "validity", bad);
    }
}

#[test]
fn assertion_rejects_non_finite_quantity() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(
            Quantity::new(value, span(0, 1), None, None, false),
            Err(AssertionError::Quantity)
        ));
        let mut input = AssertionInput::new("1");
        input.slots = Slots::new(
            vec![(
                SlotRole::new(0),
                SlotValue::Literal {
                    value: AssertionLiteral::Float(value),
                    citation: SlotCitation::Span(span(0, 1)),
                },
            )],
            vec![],
        )
        .unwrap();
        assert!(matches!(
            input.build(),
            Err(AssertionError::NonFiniteLiteral)
        ));
    }
    assert!(Quantity::new(-1.5, span(0, 4), None, None, false).is_ok());
}

fn assert_limit<T: std::fmt::Debug>(result: Result<T, AssertionError>, field: &str, limit: usize) {
    assert!(
        matches!(
            result, Err(AssertionError::Limit { field: actual_field, limit: actual_limit })
                if actual_field == field && actual_limit == limit
        ),
        "{field}: {result:?}"
    );
}

#[test]
fn assertion_count_caps_are_inclusive_for_construction_and_decode() {
    assert_eq!(MAX_FACT_TEXT_SPANS, 16);
    assert_eq!(MAX_QUANTITIES, 8);
    let mut input = AssertionInput::new("1");
    input.evidence.clear();
    assert!(matches!(input.build(), Err(AssertionError::EmptyFactText)));

    let evidence = span(0, 1);
    let quantity = Quantity::new(1.0, evidence, None, None, false).unwrap();
    let mut input = AssertionInput::new("1");
    input.evidence = vec![evidence; MAX_FACT_TEXT_SPANS];
    input.slots = Slots::new(vec![], vec![quantity; MAX_QUANTITIES]).unwrap();
    let at_limit = input.build().unwrap();
    let encoded = serde_json::to_value(&at_limit).unwrap();
    assert_eq!(
        serde_json::from_value::<Assertion>(encoded.clone()).unwrap(),
        at_limit
    );

    let mut input = AssertionInput::new("1");
    input.evidence = vec![evidence; MAX_FACT_TEXT_SPANS + 1];
    assert_limit(input.build(), "fact text spans", MAX_FACT_TEXT_SPANS);
    assert_limit(
        Slots::new(vec![], vec![quantity; MAX_QUANTITIES + 1]),
        "quantities",
        MAX_QUANTITIES,
    );
    for (path, extra) in [
        ("/fact_text", serde_json::to_value(evidence).unwrap()),
        ("/slots/quantities", serde_json::to_value(quantity).unwrap()),
    ] {
        let mut oversized = encoded.clone();
        oversized
            .pointer_mut(path)
            .unwrap()
            .as_array_mut()
            .unwrap()
            .push(extra);
        assert!(
            serde_json::from_value::<Assertion>(oversized).is_err(),
            "{path}"
        );
    }
}

#[test]
fn assertion_open_predicate_constructs_and_decodes_the_same_bounds() {
    use brain_core::nodes::assertion::{MAX_PREDICATE_GLOSS_BYTES, MAX_PREDICATE_LEMMA_BYTES};

    let span = span(0, 2);
    let lemma = "é".repeat(MAX_PREDICATE_LEMMA_BYTES / 2);
    let gloss = "é".repeat(MAX_PREDICATE_GLOSS_BYTES / 2);
    let predicate = Predicate::open(&lemma, &gloss, span).unwrap();
    assert!(predicate.is_generic_relation());
    let value = serde_json::to_value(predicate).unwrap();
    let Predicate::Open(decoded) = serde_json::from_value(value.clone()).unwrap() else {
        panic!("expected an open predicate");
    };
    assert_eq!(
        (decoded.lemma(), decoded.gloss(), decoded.surface()),
        (lemma.as_str(), gloss.as_str(), span)
    );
    for (field, invalid) in [
        ("lemma", format!("{lemma}x")),
        ("gloss", format!("{gloss}x")),
        ("lemma", String::new()),
        ("lemma", " é".into()),
        ("gloss", "x\u{0000}y".into()),
    ] {
        let mut malformed = value.clone();
        malformed["open"][field] = serde_json::json!(invalid);
        assert!(
            serde_json::from_value::<Predicate>(malformed).is_err(),
            "{field}"
        );
    }
    assert!(serde_json::from_value::<Predicate>(
        serde_json::json!({"unresolved": {"surface": span}})
    )
    .is_err());
}

#[test]
fn assertion_citation_byte_caps_are_inclusive() {
    assert_eq!(MAX_PREDICATE_SPAN_BYTES, 256);
    assert_eq!(MAX_SLOT_SPAN_BYTES, 1024);
    assert_eq!(MAX_QUANTITY_UNIT_BYTES, 64);

    let text = "é".repeat(MAX_SLOT_SPAN_BYTES / 2) + "x";
    let size = |bytes: usize| span(0, bytes.try_into().unwrap());
    let mut input = AssertionInput::new(&text);
    input.predicate = Predicate::open("state", "state", size(MAX_PREDICATE_SPAN_BYTES)).unwrap();
    input.slots = Slots::new(
        vec![(
            SlotRole::new(0),
            SlotValue::Unresolved {
                span: size(MAX_SLOT_SPAN_BYTES),
            },
        )],
        vec![Quantity::new(
            1.0,
            size(2),
            Some(size(MAX_QUANTITY_UNIT_BYTES)),
            None,
            false,
        )
        .unwrap()],
    )
    .unwrap();
    input.build().unwrap();

    assert_limit(
        Predicate::open("state", "state", size(MAX_PREDICATE_SPAN_BYTES + 1)),
        "predicate surface",
        MAX_PREDICATE_SPAN_BYTES,
    );

    let mut input = AssertionInput::new(&text);
    input.predicate = Predicate::open("state", "state", size(2)).unwrap();
    input.slots = Slots::new(
        vec![(
            SlotRole::new(0),
            SlotValue::Unresolved {
                span: size(MAX_SLOT_SPAN_BYTES + 1),
            },
        )],
        vec![],
    )
    .unwrap();
    assert_limit(input.build(), "slot", MAX_SLOT_SPAN_BYTES);

    assert_limit(
        Quantity::new(
            1.0,
            size(2),
            Some(size(MAX_QUANTITY_UNIT_BYTES + 1)),
            None,
            false,
        ),
        "quantity unit",
        MAX_QUANTITY_UNIT_BYTES,
    );
    assert_limit(
        Quantity::new(1.0, size(MAX_SLOT_SPAN_BYTES + 1), None, None, false),
        "quantity amount",
        MAX_SLOT_SPAN_BYTES,
    );
    assert_limit(
        Quantity::new(
            1.0,
            size(2),
            None,
            Some(size(MAX_SLOT_SPAN_BYTES + 1)),
            false,
        ),
        "quantity referent",
        MAX_SLOT_SPAN_BYTES,
    );
}

#[test]
fn assertion_requires_ordered_unique_slots_and_text_citations() {
    let value = SlotValue::Unresolved { span: span(0, 1) };
    for roles in [[1, 0], [1, 1]] {
        let slots = roles
            .map(|ordinal| (SlotRole::new(ordinal), value))
            .to_vec();
        assert!(matches!(
            Slots::new(slots, vec![]),
            Err(AssertionError::SlotOrder)
        ));
    }
    let mut input = AssertionInput::new("x");
    input.slots = Slots::new(
        vec![(
            SlotRole::new(0),
            SlotValue::Literal {
                value: AssertionLiteral::Text,
                citation: SlotCitation::SourceRole(SourceRole::Speaker),
            },
        )],
        vec![],
    )
    .unwrap();
    assert!(matches!(input.build(), Err(AssertionError::TextCitation)));
}

#[test]
fn assertion_fact_type_modality_legality_matrix() {
    use Modality::{Actual, Desired, Habitual, Hypothetical, Permitted, Planned, Scheduled};

    let modalities = [
        Actual,
        Habitual,
        Planned,
        Scheduled,
        Hypothetical,
        Permitted,
        Desired,
    ];
    let all = [true; 7];
    let descriptive = [true, true, false, false, true, false, true];
    for (fact_type, permitted) in [
        (FactType::Event, all),
        (FactType::State, all),
        (FactType::Relationship, all),
        (FactType::Preference, descriptive),
        (FactType::Attribute, descriptive),
        (
            FactType::Rule,
            [true, false, false, false, true, true, false],
        ),
    ] {
        for (modality, allowed) in modalities.into_iter().zip(permitted) {
            let mut input = AssertionInput::new("x");
            input.fact_type = fact_type;
            input.modality = modality;
            let result = input.build();
            if allowed {
                let assertion = result.unwrap();
                assert_eq!(assertion.fact_type(), fact_type);
                assert_eq!(assertion.modality(), modality);
            } else {
                assert!(
                    matches!(
                        result,
                        Err(AssertionError::InvalidModality { fact_type: actual_type, modality: actual_modality })
                            if actual_type == fact_type && actual_modality == modality
                    ),
                    "{fact_type:?}/{modality:?}: {result:?}"
                );
            }
        }
    }
}
