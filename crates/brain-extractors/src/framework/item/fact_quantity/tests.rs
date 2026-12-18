use super::*;

fn read(text: &str) -> Option<(String, Option<String>, String)> {
    QuantityPhrase::parse(text).map(|phrase| {
        (
            phrase.low.as_str().to_owned(),
            phrase.high.map(|high| high.as_str().to_owned()),
            phrase.unit.as_str().to_owned(),
        )
    })
}

#[test]
fn a_number_with_its_unit_written_on_reads_as_that_amount_in_any_domain() {
    // Dose, storage, temperature, torque, clock, ordinal, durations, ranges,
    // compound and exponent units, and the spaced forms.
    let cases = [
        ("500mg", "500", None, "mg"),
        ("2GB", "2", None, "GB"),
        ("85C", "85", None, "C"),
        ("25Nm", "25", None, "Nm"),
        ("10am", "10", None, "am"),
        ("3rd", "3", None, "rd"),
        ("6h", "6", None, "h"),
        ("900ms", "900", None, "ms"),
        ("3B", "3", None, "B"),
        ("5-10mg", "5", Some("10"), "mg"),
        ("60km/h", "60", None, "km/h"),
        ("40m^2", "40", None, "m^2"),
        ("37.5 C", "37.5", None, "C"),
        ("420 EUR", "420", None, "EUR"),
        ("1,200 m2", "1,200", None, "m2"),
    ];
    for (text, low, high, unit) in cases {
        assert_eq!(
            read(text),
            Some((low.to_owned(), high.map(str::to_owned), unit.to_owned())),
            "{text}"
        );
    }
}

#[test]
fn one_word_with_a_digit_among_its_letters_or_letters_first_is_never_an_amount() {
    // Parcel tracking number, VIN, interleaved SKU, model and version codes,
    // an IBAN-like account and a lot number.
    for text in [
        "1Z999AA10123456784",
        "1HGCM82633A004352",
        "12AB34",
        "4K2",
        "3B-12",
        "RTX4090",
        "v2.3.1",
        "DE89370400440532013000",
        "LOT-24-0091",
    ] {
        assert_eq!(read(text), None, "{text}");
        let literal = CandidateSlot::Literal {
            text: text.into(),
            citation: CandidateCitation::Inferred,
        };
        assert!(
            matches!(bind("quantity", &literal, None), Ok(None)),
            "{text}"
        );
    }
}
