use serde::{Deserialize, Serialize};

/// When the fact a statement states happened or began, as its claim's cited
/// time resolves on the timeline: an instant, or an interval `[start, end)`.
/// Approximate when the claim's time is uncertain at either bound.
///
/// - Medical "started warfarin on 2024-03-02" → the day `[2024-03-02, 2024-03-03)`.
/// - Code "deployed v2 at 10:05Z" → the minute starting at 10:05.
/// - "since around 2019" → from 2019, open, approximate.
///
/// Distinct from a memory's said-at: the said-at is when the source was
/// said, the occurred time is when what it says happened.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "OccurredTimeRepr")]
pub struct OccurredTime {
    start_unix_nanos: i64,
    end_unix_nanos: Option<i64>,
    approximate: bool,
}

#[derive(Deserialize)]
#[serde(rename = "OccurredTime")]
struct OccurredTimeRepr {
    start_unix_nanos: i64,
    end_unix_nanos: Option<i64>,
    approximate: bool,
}

impl TryFrom<OccurredTimeRepr> for OccurredTime {
    type Error = &'static str;

    fn try_from(value: OccurredTimeRepr) -> Result<Self, Self::Error> {
        Self::new(
            value.start_unix_nanos,
            value.end_unix_nanos,
            value.approximate,
        )
        .ok_or("occurred time end must be after start")
    }
}

impl OccurredTime {
    /// An occurred time starting at `start`, ending at `end` when the time
    /// bounds one. Refuses an end not after the start.
    #[must_use]
    pub fn new(
        start_unix_nanos: i64,
        end_unix_nanos: Option<i64>,
        approximate: bool,
    ) -> Option<Self> {
        if end_unix_nanos.is_some_and(|end| end <= start_unix_nanos) {
            return None;
        }
        Some(Self {
            start_unix_nanos,
            end_unix_nanos,
            approximate,
        })
    }

    #[must_use]
    pub const fn start_unix_nanos(self) -> i64 {
        self.start_unix_nanos
    }

    #[must_use]
    pub const fn end_unix_nanos(self) -> Option<i64> {
        self.end_unix_nanos
    }

    #[must_use]
    pub const fn approximate(self) -> bool {
        self.approximate
    }

    /// The start as an unsigned instant, for readers whose times start at the
    /// Unix epoch; `None` before it.
    #[must_use]
    pub fn start_after_epoch(self) -> Option<u64> {
        u64::try_from(self.start_unix_nanos).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::OccurredTime;

    #[test]
    fn an_occurred_interval_refuses_an_end_not_after_its_start() {
        assert!(OccurredTime::new(10, Some(10), false).is_none());
        assert!(OccurredTime::new(10, Some(9), false).is_none());
        let day = OccurredTime::new(10, Some(20), true).expect("interval");
        assert_eq!(
            (
                day.start_unix_nanos(),
                day.end_unix_nanos(),
                day.approximate()
            ),
            (10, Some(20), true)
        );
        assert_eq!(
            OccurredTime::new(-5, None, false).and_then(OccurredTime::start_after_epoch),
            None
        );
    }
}
