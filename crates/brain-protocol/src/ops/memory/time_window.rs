//! The said-at window a RECALL may carry.

use brain_core::Error;

use super::RecallRequest;

/// When the memories a RECALL asks about were said, in one of two forms.
///
/// - **Range**: `from_unix_nanos` (inclusive) and/or `until_unix_nanos`
///   (exclusive), with no `reference_unix_nanos`. The window is exactly this
///   range; numeric dates in the cue are not read.
/// - **Reference**: only `reference_unix_nanos`, the instant the question is
///   asked at. The window is formed from the numeric dates the cue writes, and
///   a date written without a year is placed at its latest occurrence on or
///   before the reference.
///
/// With no window, numeric dates the cue writes with a year still form one;
/// a date without a year forms none. The window raises the memories said
/// inside it in the ranking and never removes a memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecallTimeWindowWire {
    /// Inclusive lower bound in signed Unix nanoseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_unix_nanos: Option<i64>,
    /// Exclusive upper bound in signed Unix nanoseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub until_unix_nanos: Option<i64>,
    /// The instant the question is asked at, in signed Unix nanoseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_unix_nanos: Option<i64>,
}

/// Refuse a window that is neither one range nor one reference.
pub fn validate_time_window(req: &RecallRequest) -> Result<(), Error> {
    let Some(window) = req.time_window else {
        return Ok(());
    };
    let ranged = window.from_unix_nanos.is_some() || window.until_unix_nanos.is_some();
    match (ranged, window.reference_unix_nanos) {
        (true, Some(_)) => Err(invalid_argument(
            "time_window takes a range or a reference_unix_nanos, not both",
        )),
        (false, None) => Err(invalid_argument(
            "time_window needs from_unix_nanos, until_unix_nanos or reference_unix_nanos",
        )),
        _ => match (window.from_unix_nanos, window.until_unix_nanos) {
            (Some(from), Some(until)) if from >= until => Err(invalid_argument(
                "time_window from_unix_nanos must precede until_unix_nanos",
            )),
            _ => Ok(()),
        },
    }
}

fn invalid_argument(message: &str) -> Error {
    Error::InvalidArgument(message.into())
}
