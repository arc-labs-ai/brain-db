use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

#[cfg(feature = "enabled")]
use crate::{at_least, Level};
#[cfg(not(feature = "enabled"))]
use std::marker::PhantomData;
#[cfg(feature = "enabled")]
use std::time::Instant;

/// Receives elapsed wall time for a completed poll.
pub trait PollSink {
    /// Adds the poll duration in nanoseconds. Implementations should avoid allocation and blocking.
    fn add_busy_ns(&self, ns: u64);
}

/// Forwards polls to a pinned future and optionally records wall time spent inside each poll.
pub struct PollTimer<'a, F: ?Sized, S: PollSink> {
    future: Pin<&'a mut F>,
    #[cfg(feature = "enabled")]
    sink: Option<S>,
    #[cfg(not(feature = "enabled"))]
    _sink: PhantomData<S>,
}

// Moving the wrapper moves only the pinned reference and the unpinned sink.
impl<F: ?Sized, S: PollSink> Unpin for PollTimer<'_, F, S> {}

impl<'a, F: ?Sized, S: PollSink> PollTimer<'a, F, S> {
    /// Wraps a pinned future without allocation or clock reads. Disabled builds discard the sink.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn new(future: Pin<&'a mut F>, sink: Option<S>) -> Self {
        #[cfg(not(feature = "enabled"))]
        drop(sink);
        Self {
            future,
            #[cfg(feature = "enabled")]
            sink,
            #[cfg(not(feature = "enabled"))]
            _sink: PhantomData,
        }
    }
}

impl<F: Future + ?Sized, S: PollSink> PollTimer<'_, F, S> {
    #[cfg(feature = "enabled")]
    #[inline]
    fn poll_at_tier(&mut self, cx: &mut Context<'_>, detailed: bool) -> Poll<F::Output> {
        if let Some(sink) = self.sink.as_ref().filter(|_| detailed) {
            let started = Instant::now();
            let result = self.future.as_mut().poll(cx);
            let ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            sink.add_busy_ns(ns);
            result
        } else {
            self.future.as_mut().poll(cx)
        }
    }
}

impl<F: Future + ?Sized, S: PollSink> Future for PollTimer<'_, F, S> {
    type Output = F::Output;

    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let timer = self.get_mut();
        #[cfg(feature = "enabled")]
        {
            timer.poll_at_tier(cx, timer.sink.is_some() && at_least(Level::Detailed))
        }
        #[cfg(not(feature = "enabled"))]
        {
            timer.future.as_mut().poll(cx)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::task::Waker;

    struct PollCount<'a>(&'a Cell<u32>);

    impl PollSink for PollCount<'_> {
        fn add_busy_ns(&self, _: u64) {
            self.0.set(self.0.get() + 1);
        }
    }

    #[test]
    fn poll_timer_counts_only_at_detailed() {
        let calls = Cell::new(0);
        let polls = Cell::new(0);
        let mut future = std::pin::pin!(std::future::poll_fn(|_| {
            polls.set(polls.get() + 1);
            if polls.get() == 3 {
                Poll::Ready(42)
            } else {
                Poll::Pending
            }
        }));
        let mut cx = Context::from_waker(Waker::noop());
        let mut timer = PollTimer::new(future.as_mut(), Some(PollCount(&calls)));

        #[cfg(feature = "enabled")]
        {
            assert_eq!(timer.poll_at_tier(&mut cx, false), Poll::Pending);
            assert_eq!(calls.get(), 0);
            assert_eq!(timer.poll_at_tier(&mut cx, true), Poll::Pending);
            assert_eq!(calls.get(), 1);
            assert_eq!(timer.poll_at_tier(&mut cx, true), Poll::Ready(42));
            assert_eq!(calls.get(), 2);
        }
        #[cfg(not(feature = "enabled"))]
        {
            let mut timer = Pin::new(&mut timer);
            assert_eq!(timer.as_mut().poll(&mut cx), Poll::Pending);
            assert_eq!(timer.as_mut().poll(&mut cx), Poll::Pending);
            assert_eq!(timer.as_mut().poll(&mut cx), Poll::Ready(42));
            assert_eq!(calls.get(), 0);
        }
        assert_eq!(polls.get(), 3);
    }
}
