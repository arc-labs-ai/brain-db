//! A quantity as the composer types it: its amount in digits, its unit as the
//! quote writes it, how the amount bounds the value, and an ISO 8601 duration
//! when the amount is a span of time. Brain reads no number, unit or bound
//! words of any language; it checks the typed amount and cites the amount and
//! unit inside the filler's quote where the quote writes them.

use brain_core::nodes::assertion_derivation::{
    CandidateCitation, CandidateQuantity, CandidateQuantityOf, CandidateQuantityParts,
    CandidateQuantitySpans, CandidateSlot, CitationRef,
};
use brain_core::nodes::{QuantityBound, QuantityUnit, QuantityValue};
use brain_core::time::Span;
use serde::Deserialize;

/// How the composer says a stated amount bounds the value it measures.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum WireBound {
    Exact,
    Approx,
    Min,
    Max,
    Range,
}

/// The composer's typed reading of a quoted or inferred amount.
#[derive(Clone, Debug, Deserialize)]
pub struct TypedQuantity {
    /// The amount in decimal digits; a range's low end.
    value: Box<str>,
    /// A range's high end; absent for every other bound.
    #[serde(default)]
    high: Option<Box<str>>,
    /// The unit or counted noun exactly as the quote writes it.
    unit: Box<str>,
    bound: WireBound,
    /// What the amount measures, when the quote states it beside the amount.
    #[serde(default)]
    property: Option<Box<str>>,
    /// The amount as an ISO 8601 duration, when it is a span of time.
    #[serde(default)]
    duration: Option<Box<str>>,
}

/// The circumstance kind of a calculated quantity, a label of Brain's compose
/// output conventions.
const DERIVED_QUANTITY: &str = "derived_quantity";

/// The circumstance kind of a duration that covers both pieces of a fact split
/// at its writing time, a label of Brain's compose instruction.
const TOTAL_DURATION: &str = "total_duration";

impl TypedQuantity {
    /// The quantity the composer typed for the filler `value`, labelled `kind`.
    /// A typed amount that is not a decimal, a high end outside a range, a
    /// range without one, or an empty unit types nothing, and the filler stays
    /// the literal it was.
    pub fn bind(
        &self,
        kind: &str,
        value: &CandidateSlot,
        of: Option<(&str, Option<CitationRef>)>,
    ) -> Option<CandidateSlot> {
        let CandidateSlot::Literal { text, citation } = value else {
            return None;
        };
        let (amount, bound) = match (self.bound, self.high.as_deref()) {
            (WireBound::Range, Some(high)) => (
                QuantityValue::Range {
                    low: self.value.clone(),
                    high: high.into(),
                },
                QuantityBound::Exact,
            ),
            (WireBound::Range, None) | (_, Some(_)) => return None,
            (WireBound::Exact, None) => (
                QuantityValue::Value(self.value.clone()),
                QuantityBound::Exact,
            ),
            (WireBound::Approx, None) => (
                QuantityValue::Value(self.value.clone()),
                QuantityBound::Approximate,
            ),
            (WireBound::Min, None) => (
                QuantityValue::Value(self.value.clone()),
                QuantityBound::AtLeast,
            ),
            (WireBound::Max, None) => (
                QuantityValue::Value(self.value.clone()),
                QuantityBound::AtMost,
            ),
        };
        if self.unit.trim().is_empty() {
            return None;
        }
        let spans = match citation {
            CandidateCitation::Quote(CitationRef::Text(quote)) => {
                self.cited_parts(text, *quote, &amount)
            }
            _ => (None, None),
        };
        let inferred = *citation == CandidateCitation::Inferred;
        let derived = kind == DERIVED_QUANTITY;
        let property = self
            .property
            .as_deref()
            .filter(|property| !property.trim().is_empty())
            .unwrap_or(if derived { "quantity" } else { kind });
        let quantity = CandidateQuantity::new(CandidateQuantityParts {
            value: amount,
            unit: QuantityUnit {
                text: self.unit.clone(),
                code: None,
            },
            property: property.into(),
            of: of.map(|(role, _)| CandidateQuantityOf::Role(role.into())),
            bound,
            subset_of: None,
            inferred: inferred && !derived,
            derived: inferred && derived,
            spans: CandidateQuantitySpans {
                value: spans.0,
                unit: spans.1,
                of: of.and_then(|(_, citation)| citation),
            },
        })
        .ok()?;
        Some(CandidateSlot::Quantity {
            value: Box::new(quantity),
            citation: *citation,
        })
    }

    /// The exact length of the span of time this amount states, in
    /// nanoseconds, for a filler labelled `kind`: only an exact amount whose
    /// ISO 8601 duration counts fixed-length units (weeks, days, hours,
    /// minutes, seconds). A calendar unit of varying length (years, months), a
    /// bounded or approximate amount, or a duration covering both pieces of a
    /// split fact states none.
    pub fn duration_nanos(&self, kind: &str) -> Option<i128> {
        if self.bound != WireBound::Exact || kind == TOTAL_DURATION {
            return None;
        }
        iso_duration_nanos(self.duration.as_deref()?)
    }

    /// The spans of the amount and the unit inside `quote`, whose text is
    /// `text`. The amount is the run of numerals equal in value to the typed
    /// decimal (a range's from its low end's start to its high end's end); the
    /// unit is the typed unit's first occurrence outside the amount.
    fn cited_parts(
        &self,
        text: &str,
        quote: Span,
        amount: &QuantityValue,
    ) -> (Option<CitationRef>, Option<CitationRef>) {
        let runs = numeral_runs(text);
        let (low, high) = match amount {
            QuantityValue::Value(value) => (value, value),
            QuantityValue::Range { low, high } => (low, high),
        };
        let low_run = runs
            .iter()
            .find(|run| same_decimal(&text[run.0..run.1], low));
        let amount_span = low_run.and_then(|&(start, end)| {
            if low == high {
                return Some((start, end));
            }
            runs.iter()
                .find(|run| run.0 >= end && same_decimal(&text[run.0..run.1], high))
                .map(|&(_, high_end)| (start, high_end))
        });
        let unit_span = text
            .match_indices(self.unit.as_ref())
            .map(|(at, unit)| (at, at + unit.len()))
            .find(|&(start, end)| {
                amount_span.is_none_or(|(low, high)| end <= low || start >= high)
            });
        let cite = |(start, end): (usize, usize)| {
            let start = quote.start().checked_add(u32::try_from(start).ok()?)?;
            let end = quote.start().checked_add(u32::try_from(end).ok()?)?;
            Span::new(start, end).ok().map(CitationRef::Text)
        };
        (amount_span.and_then(cite), unit_span.and_then(cite))
    }
}

/// The byte ranges of `text` written as numerals: decimal digits with the
/// separators a numeral carries inside it, and a sign before it that follows
/// no letter or digit (a dash between two numerals separates them).
fn numeral_runs(text: &str) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut start = None;
    let mut last_digit = 0;
    let mut previous: Option<char> = None;
    for (at, ch) in text.char_indices() {
        let digit = ch.is_ascii_digit();
        let joiner = matches!(ch, ',' | '.' | '\'' | '\u{2019}' | '\u{202F}' | '\u{00A0}');
        let sign = matches!(ch, '-' | '\u{2212}' | '+');
        match start {
            Some(_) if digit => last_digit = at + ch.len_utf8(),
            Some(_) if joiner => {}
            Some(begin) => {
                runs.push((begin, last_digit));
                start = None;
            }
            None => {}
        }
        let after_word = previous.is_some_and(char::is_alphanumeric);
        previous = Some(ch);
        if start.is_none() && (digit || sign) {
            let signed = sign
                && !after_word
                && text[at + ch.len_utf8()..]
                    .chars()
                    .next()
                    .is_some_and(|next| next.is_ascii_digit());
            if digit || signed {
                start = Some(at);
                last_digit = at + ch.len_utf8();
            }
        }
    }
    if let Some(begin) = start {
        runs.push((begin, last_digit));
    }
    runs
}

/// Whether the numeral `written` states the decimal `typed`: read with its
/// group separators dropped, or with one comma or full stop as its decimal
/// mark, as numerals are written in any locale.
fn same_decimal(written: &str, typed: &str) -> bool {
    let signed = written.replace('\u{2212}', "-");
    let digits_only = |keep: char| -> String {
        signed
            .chars()
            .filter(|ch| ch.is_ascii_digit() || matches!(ch, '-' | '+') || *ch == keep)
            .map(|ch| if ch == keep { '.' } else { ch })
            .collect()
    };
    [digits_only('.'), digits_only(',')].iter().any(|reading| {
        QuantityValue::compare_decimals(reading.trim_start_matches('+'), typed)
            .is_ok_and(std::cmp::Ordering::is_eq)
    })
}

/// The length of an ISO 8601 duration (`P3D`, `PT10M`, `P2W`, `PT1.5H`) in
/// nanoseconds, when every designator it holds has a fixed length.
fn iso_duration_nanos(duration: &str) -> Option<i128> {
    const SECOND: i128 = 1_000_000_000;
    let body = duration.trim().strip_prefix('P')?;
    let (date, time) = body.split_once('T').unwrap_or((body, ""));
    if body.is_empty() || (body.contains('T') && time.is_empty()) {
        return None;
    }
    let mut total: i128 = 0;
    for (part, units) in [
        (date, &[('W', 604_800), ('D', 86_400)][..]),
        (time, &[('H', 3_600), ('M', 60), ('S', 1)][..]),
    ] {
        let mut rest = part;
        let mut allowed = units;
        while !rest.is_empty() {
            let at = rest.find(|ch: char| ch.is_ascii_alphabetic())?;
            let (amount, tail) = rest.split_at(at);
            let designator = tail.chars().next()?;
            let position = allowed.iter().position(|(unit, _)| *unit == designator)?;
            let seconds = allowed[position].1;
            allowed = &allowed[position + 1..];
            total = total.checked_add(scaled(amount, seconds * SECOND)?)?;
            rest = &tail[1..];
        }
    }
    Some(total)
}

/// `amount` (digits with an optional fractional part) times `scale`, exact to
/// the nanosecond.
fn scaled(amount: &str, scale: i128) -> Option<i128> {
    let (whole, fraction) = amount.split_once(['.', ',']).unwrap_or((amount, ""));
    if whole.is_empty()
        || !whole
            .bytes()
            .chain(fraction.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let digits = u32::try_from(fraction.len())
        .ok()
        .filter(|len| *len <= 18)?;
    let unit = 10i128.pow(digits);
    let value =
        whole
            .parse::<i128>()
            .ok()?
            .checked_mul(unit)?
            .checked_add(if fraction.is_empty() {
                0
            } else {
                fraction.parse().ok()?
            })?;
    let product = value.checked_mul(scale)?;
    (product % unit == 0).then_some(product / unit)
}

#[cfg(test)]
mod tests;
