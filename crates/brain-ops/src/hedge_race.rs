//! A request and its one hedge, raced until one answers.
//!
//! Both hedged embeds, a recall's query cue and a write window's pass, share
//! these terms: at most two requests and never a third, a failure is only
//! waited out while the other request is still open, the loser is dropped as
//! soon as the winner answers (which cancels its provider call), and when both
//! fail the first request's error is the answer.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use brain_embed::EmbedError;

use crate::query_hedge::HedgeOutcome;

/// One embedding request in flight.
pub type Request<'a, T> = Pin<Box<dyn Future<Output = Result<T, EmbedError>> + Send + 'a>>;

/// Poll `primary` until it settles or `delay` passes on the shard's Glommio
/// executor. `Some` is the primary's answer; `None` means the delay passed
/// with the primary still open.
pub async fn before_delay<T>(
    primary: &mut Request<'_, T>,
    delay: Duration,
) -> Option<Result<T, EmbedError>> {
    let mut timer = None;
    std::future::poll_fn(|cx| {
        if let Poll::Ready(result) = primary.as_mut().poll(cx) {
            return Poll::Ready(Some(result));
        }
        let timer = timer.get_or_insert_with(|| glommio::timer::Timer::new(delay));
        match Pin::new(timer).poll(cx) {
            Poll::Ready(_) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

/// The first request and its hedge, polled together until one answers or both
/// have failed. Dropping it drops whichever request is still open.
pub struct Race<'a, T> {
    primary: Option<Request<'a, T>>,
    hedge: Option<Request<'a, T>>,
    primary_error: Option<EmbedError>,
    hedge_error: Option<EmbedError>,
}

impl<'a, T> Race<'a, T> {
    pub fn new(primary: Request<'a, T>, hedge: Request<'a, T>) -> Self {
        Self {
            primary: Some(primary),
            hedge: Some(hedge),
            primary_error: None,
            hedge_error: None,
        }
    }
}

impl<T> Future for Race<'_, T> {
    type Output = (Result<T, EmbedError>, HedgeOutcome);

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let race = &mut *self;
        if let Some(Poll::Ready(result)) = race.primary.as_mut().map(|f| f.as_mut().poll(cx)) {
            race.primary = None;
            match result {
                Ok(value) => {
                    race.hedge = None;
                    return Poll::Ready((Ok(value), HedgeOutcome::PrimaryWon));
                }
                Err(error) => race.primary_error = Some(error),
            }
        }
        if let Some(Poll::Ready(result)) = race.hedge.as_mut().map(|f| f.as_mut().poll(cx)) {
            race.hedge = None;
            match result {
                Ok(value) => {
                    race.primary = None;
                    return Poll::Ready((Ok(value), HedgeOutcome::HedgeWon));
                }
                Err(error) => race.hedge_error = Some(error),
            }
        }
        if race.primary.is_some() || race.hedge.is_some() {
            return Poll::Pending;
        }
        let error = race
            .primary_error
            .take()
            .or_else(|| race.hedge_error.take())
            .expect("a finished request without an answer left its error");
        Poll::Ready((Err(error), HedgeOutcome::BothFailed))
    }
}
