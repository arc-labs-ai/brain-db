use crate::Histogram;

#[cfg(feature = "enabled")]
use crate::{at_least, Level};
#[cfg(not(feature = "enabled"))]
use std::marker::PhantomData;
#[cfg(feature = "enabled")]
use std::time::Instant;

/// Records a stage duration at most once, without allocating.
pub struct StageTimer<'a> {
    #[cfg(feature = "enabled")]
    active: Option<(&'a Histogram, Instant)>,
    #[cfg(not(feature = "enabled"))]
    histogram: PhantomData<&'a Histogram>,
}

impl<'a> StageTimer<'a> {
    /// Starts a guard. Reads the clock only at the timers tier or above.
    #[cfg(feature = "enabled")]
    #[inline]
    pub fn new(histogram: &'a Histogram) -> Self {
        Self::start(histogram, at_least(Level::Timers))
    }

    #[cfg(feature = "enabled")]
    #[inline]
    fn start(histogram: &'a Histogram, timed: bool) -> Self {
        Self {
            active: timed.then(|| (histogram, Instant::now())),
        }
    }

    /// Creates an inert guard without reading the clock.
    #[cfg(not(feature = "enabled"))]
    #[inline(always)]
    pub fn new(_: &'a Histogram) -> Self {
        Self {
            histogram: PhantomData,
        }
    }

    /// Consumes the guard and records elapsed time if timing was active.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn stop(self) {
        drop(self);
    }

    /// Consumes the guard without reading the clock or recording a sample.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn cancel(self) {
        #[cfg(feature = "enabled")]
        {
            let mut timer = self;
            timer.active = None;
        }
    }
}

#[cfg(feature = "enabled")]
impl Drop for StageTimer<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some((histogram, started)) = self.active.take() {
            histogram.observe_duration(started.elapsed());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Buckets, Unit};

    static BUCKETS: Buckets = Buckets {
        le: &[1.0, 10.0],
        unit: Unit::Millis,
    };

    fn start_timer(histogram: &Histogram) -> StageTimer<'_> {
        #[cfg(feature = "enabled")]
        return StageTimer::start(histogram, true);
        #[cfg(not(feature = "enabled"))]
        return StageTimer::new(histogram);
    }

    #[test]
    fn stage_timer_records_once() {
        let histogram = Histogram::new(&BUCKETS);
        start_timer(&histogram).stop();
        let expected = u64::from(crate::ENABLED);
        assert_eq!(histogram.snapshot().count, expected);

        drop(start_timer(&histogram));
        assert_eq!(histogram.snapshot().count, 2 * expected);
    }

    #[test]
    fn stage_timer_cancel_records_nothing() {
        let histogram = Histogram::new(&BUCKETS);
        start_timer(&histogram).cancel();
        #[cfg(feature = "enabled")]
        drop(StageTimer::start(&histogram, false));
        assert_eq!(histogram.snapshot().count, 0);
    }
}
