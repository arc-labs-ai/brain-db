use std::{borrow::Cow, sync::LazyLock};

use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateQuantity, CandidateQuantityOf, CandidateQuantityParts,
    CandidateQuantitySpans, CandidateSlot, CitationRef, ComposeReason,
};
use brain_core::nodes::{QuantityUnit, QuantityValue};
use brain_core::time::Span;
use regex::{Match, Regex};

pub fn bind(
    kind: &str,
    value: &CandidateSlot,
    of: Option<(&str, Option<CitationRef>)>,
) -> Result<Option<CandidateSlot>, ComposeReason> {
    let CandidateSlot::Literal { text, citation } = value else {
        return Ok(None);
    };
    let Some(phrase) = QuantityPhrase::parse(text) else {
        return Ok(None);
    };
    let unit = QuantityUnit {
        text: phrase.unit.as_str().into(),
        code: None,
    };
    let value = match phrase.high {
        Some(high) => QuantityValue::Range {
            low: decimal(phrase.low.as_str()).into(),
            high: decimal(high.as_str()).into(),
        },
        None => QuantityValue::Value(decimal(phrase.low.as_str()).into()),
    };
    let cited = |start, end| {
        let CandidateCitation::Quote(CitationRef::Text(quote)) = *citation else {
            return None;
        };
        let phrase_start = quote
            .start()
            .checked_add(u32::try_from(phrase.start).ok()?)?;
        let start = phrase_start.checked_add(u32::try_from(start).ok()?)?;
        let end = phrase_start.checked_add(u32::try_from(end).ok()?)?;
        Span::new(start, end).ok().map(CitationRef::Text)
    };
    let quantity = CandidateQuantity::new(CandidateQuantityParts {
        value,
        unit,
        property: phrase
            .property
            .unwrap_or(if kind == "derived_quantity" {
                "quantity"
            } else {
                kind
            })
            .into(),
        of: of.map(|(role, _)| CandidateQuantityOf::Role(role.into())),
        approximate: phrase.approximate,
        subset_of: None,
        inferred: *citation == CandidateCitation::Inferred && kind != "derived_quantity",
        derived: *citation == CandidateCitation::Inferred && kind == "derived_quantity",
        spans: CandidateQuantitySpans {
            value: cited(phrase.low.start(), phrase.high.unwrap_or(phrase.low).end()),
            unit: cited(phrase.unit.start(), phrase.unit.end()),
            of: of.and_then(|(_, citation)| citation),
        },
    })?;
    Ok(Some(CandidateSlot::Quantity {
        value: Box::new(quantity),
        citation: *citation,
    }))
}

struct QuantityPhrase<'a> {
    start: usize,
    low: Match<'a>,
    high: Option<Match<'a>>,
    unit: Match<'a>,
    property: Option<&'a str>,
    approximate: bool,
}

const APPROXIMATION: &str = r"(?i)\b(?:about|around|approximately|roughly|nearly)\b";

static APPROXIMATE: LazyLock<Regex> = LazyLock::new(|| Regex::new(APPROXIMATION).unwrap());
static QUALIFIED_AMOUNT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(
        r"(?i)^\s*(?:(?<approx>{APPROXIMATION})\s+|(?<bound>at\s+least|at\s+most|up\s+to|between)\b)"
    ))
    .unwrap()
});

pub fn is_approximate(text: &str) -> bool {
    APPROXIMATE.is_match(text)
}

/// A unit written onto its number is the letters after the digits: no decimal
/// digit follows a letter of it, except an exponent after `^` ("5m^2").
static WRITTEN_ON_UNIT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^[^\p{Nd}]*(?:\^\p{Nd}+[^\p{Nd}]*)*$").unwrap());

static MEASUREMENT: LazyLock<Regex> = LazyLock::new(|| {
    let amount = r"[+−-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?";
    Regex::new(&format!(
        r"(?x) ^\s*
        (?:(?<before>[^\p{{Nd}}\p{{Sc}}+−-]+?)\s+)?
        (?:(?<currency>\p{{Sc}})\s*)?
        (?<low>{amount})
        (?: (?:\s*[-–—]\s*|\s+(?i:to)\s+)
            (?:(?<high_currency>\p{{Sc}})\s*)? (?<high>{amount})
        )?
        (?:\s*(?<unit>[%‰°][\p{{L}}]*|\p{{L}}[\p{{L}}\p{{M}}\p{{N}}/·^–-]*))?
        (?:['’])?
        (?:\s+(?:(?i:of)\s+)?(?<after>\S(?:.*\S)?))? \s*$"
    ))
    .unwrap()
});

impl<'a> QuantityPhrase<'a> {
    /// Reads an amount with its unit. One word that starts with a number reads
    /// as that number and a unit only in the shape digits-then-letters ("500mg",
    /// "2GB", "10am", "3rd", "3B"); a digit among the letters after the number
    /// ("1Z999AA10123456784", "12AB34") makes the word a code, never an amount.
    fn parse(text: &'a str) -> Option<Self> {
        let qualifier = QUALIFIED_AMOUNT.captures(text);
        if qualifier
            .as_ref()
            .is_some_and(|parts| parts.name("bound").is_some())
        {
            return None;
        }
        let start = qualifier
            .as_ref()
            .map_or(0, |parts| parts.get(0).unwrap().end());
        let parts = MEASUREMENT.captures(&text[start..])?;
        let currency = parts.name("currency");
        let suffix = parts.name("unit");
        let unit = match (currency, suffix) {
            (Some(unit), None) | (None, Some(unit)) => unit,
            _ => return None,
        };
        let low = parts.name("low")?;
        let high = parts.name("high");
        if suffix.is_some_and(|unit| {
            unit.start() == high.unwrap_or(low).end() && !WRITTEN_ON_UNIT.is_match(unit.as_str())
        }) {
            return None;
        }
        if unit.as_str().eq_ignore_ascii_case("of")
            || parts
                .name("high_currency")
                .is_some_and(|other| currency.is_none_or(|unit| unit.as_str() != other.as_str()))
        {
            return None;
        }
        let before = parts.name("before").map(|part| part.as_str().trim());
        let after = parts.name("after").map(|part| part.as_str());
        if before.is_some() && after.is_some() {
            return None;
        }
        Some(Self {
            start,
            low,
            high,
            unit,
            property: before.or(after),
            approximate: qualifier.is_some(),
        })
    }
}

fn decimal(text: &str) -> Cow<'_, str> {
    if text.contains([',', '−']) {
        Cow::Owned(text.replace(',', "").replace('−', "-"))
    } else {
        Cow::Borrowed(text)
    }
}

pub fn duration_nanos(kind: &str, value: &str) -> Option<i128> {
    if !(kind == "quantity" || kind.contains("duration")) || kind == "total_duration" {
        return None;
    }
    let phrase = QuantityPhrase::parse(value)?;
    if phrase.high.is_some() || phrase.approximate {
        return None;
    }
    let seconds: i128 = match phrase
        .unit
        .as_str()
        .to_ascii_lowercase()
        .trim_end_matches('s')
    {
        "second" => 1,
        "minute" => 60,
        "hour" => 3_600,
        "day" => 86_400,
        "week" => 604_800,
        _ => return None,
    };
    let low = decimal(phrase.low.as_str());
    if low.starts_with('-') {
        return None;
    }
    let (whole, fraction) = low.split_once('.').unwrap_or((&low, ""));
    let whole = whole.parse::<i128>().ok()?.checked_mul(1_000_000_000)?;
    let fraction = if fraction.is_empty() {
        0
    } else {
        let scale = 9u32.checked_sub(fraction.len().try_into().ok()?)?;
        fraction
            .parse::<i128>()
            .ok()?
            .checked_mul(10i128.pow(scale))?
    };
    whole.checked_add(fraction)?.checked_mul(seconds)
}

#[cfg(test)]
mod tests;
