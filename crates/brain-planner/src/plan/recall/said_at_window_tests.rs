use brain_protocol::ops::memory::RecallTimeWindowWire;

use super::*;

const DAY: i64 = 86_400 * 1_000_000_000;

fn at(year: i32, month: u8, day: u8) -> i64 {
    i64::try_from(
        CivilDateTime::new(year, month, day, 0, 0, 0, 0)
            .unwrap()
            .utc_nanos(),
    )
    .unwrap()
}

fn day(year: i32, month: u8, day: u8) -> SaidAtSpan {
    let start = at(year, month, day);
    SaidAtSpan::new(Some(start), Some(start + DAY)).unwrap()
}

fn spans(cue: &str, reference: Option<i64>) -> Vec<SaidAtSpan> {
    SaidAtWindow::of_cue(cue, reference).map_or_else(Vec::new, |window| window.spans().to_vec())
}

#[test]
fn an_iso_date_in_the_cue_is_that_utc_day() {
    assert_eq!(
        spans("Which valve did Okoro replace on 2023-05-07?", None),
        [day(2023, 5, 7)]
    );
    assert_eq!(
        spans("logged 2023-05-07T10:30:00Z by the sensor", None),
        [day(2023, 5, 7)]
    );
}

#[test]
fn a_non_english_numeric_date_with_the_year_last_is_read_by_its_parts() {
    assert_eq!(
        spans("Was hat Okoro am 25.05.2023 ersetzt?", None),
        [day(2023, 5, 25)]
    );
    assert_eq!(
        spans("Qu'a fait Okoro le 25/05/2023 ?", None),
        [day(2023, 5, 25)]
    );
    assert_eq!(
        spans("2023年5月7日に何をしましたか 2023/5/7", None),
        [day(2023, 5, 7)]
    );
}

#[test]
fn a_date_whose_day_and_month_could_swap_covers_both_readings() {
    assert_eq!(
        spans("Was geschah am 07.05.2023?", None),
        [day(2023, 5, 7), day(2023, 7, 5)]
    );
    assert_eq!(spans("on 05/05/2023", None), [day(2023, 5, 5)]);
}

#[test]
fn a_year_and_month_is_the_whole_month() {
    let may = SaidAtSpan::new(Some(at(2023, 5, 1)), Some(at(2023, 6, 1))).unwrap();
    assert_eq!(spans("during 2023-05", None), [may]);
    assert_eq!(spans("im 05/2023", None), [may]);
    let december = SaidAtSpan::new(Some(at(2023, 12, 1)), Some(at(2024, 1, 1))).unwrap();
    assert_eq!(spans("2023-12", None), [december]);
}

#[test]
fn a_date_without_a_year_needs_the_reference_instant() {
    assert!(spans("Was geschah am 25.05.?", None).is_empty());
    let reference = at(2024, 3, 10) + 3_600 * 1_000_000_000;
    assert_eq!(
        spans("Was geschah am 25.05.?", Some(reference)),
        [day(2023, 5, 25)]
    );
    assert_eq!(
        spans("what about 3/1", Some(reference)),
        [day(2024, 1, 3), day(2024, 3, 1)]
    );
}

#[test]
fn numbers_that_are_not_dates_form_no_window() {
    for cue in [
        "she ran 3.5 km",
        "version 1.2.3 shipped",
        "the 2023.5 release",
        "build v2023-05-07 failed",
        "call 555-123-4567",
        "the 2023/24 season",
        "10.000 people came",
        "on 31.02.2023",
        "how was it?",
    ] {
        assert!(spans(cue, None).is_empty(), "{cue}");
    }
}

#[test]
fn a_request_range_is_the_window_and_the_cue_dates_are_not_read() {
    let window = RecallTimeWindowWire {
        from_unix_nanos: Some(10),
        until_unix_nanos: Some(20),
        reference_unix_nanos: None,
    };
    let formed = SaidAtWindow::of_request("on 2023-05-07", Some(&window)).unwrap();
    assert_eq!(
        formed.spans(),
        [SaidAtSpan::new(Some(10), Some(20)).unwrap()]
    );
    assert!(formed.contains(10) && formed.contains(19));
    assert!(!formed.contains(20) && !formed.contains(9));
}

#[test]
fn a_reference_reads_the_cue_dates() {
    let window = RecallTimeWindowWire {
        reference_unix_nanos: Some(at(2024, 3, 10)),
        ..RecallTimeWindowWire::default()
    };
    let formed = SaidAtWindow::of_request("am 25.05.", Some(&window)).unwrap();
    assert_eq!(formed.spans(), [day(2023, 5, 25)]);
    assert_eq!(SaidAtWindow::of_request("how was it?", Some(&window)), None);
}
