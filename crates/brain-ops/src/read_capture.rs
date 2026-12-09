//! The per-request collector of space reads for a recall trace. A request
//! that asks for a trace installs it while its future is polled; the
//! retrievers record each space they read into whichever collector is
//! installed on their thread.

use crate::index::read_trace::{ReadTrace, SpaceRead};

thread_local! {
    static ACTIVE_READ: std::cell::RefCell<Option<std::sync::Arc<parking_lot::Mutex<ReadTrace>>>> =
        const { std::cell::RefCell::new(None) };
}

struct ReadScope(Option<std::sync::Arc<parking_lot::Mutex<ReadTrace>>>);

impl Drop for ReadScope {
    fn drop(&mut self) {
        ACTIVE_READ.with(|active| *active.borrow_mut() = self.0.take());
    }
}

/// Collects only while this request is being polled. Suspended and cancelled
/// requests leave no collector installed on the executor thread.
pub async fn capture<F: std::future::Future>(
    enabled: bool,
    future: F,
) -> (
    F::Output,
    Vec<brain_protocol::envelope::response::RecallTraceSpaceRead>,
) {
    if !enabled {
        return (future.await, Vec::new());
    }
    let trace = std::sync::Arc::new(parking_lot::Mutex::new(ReadTrace::cold(0)));
    let mut future = std::pin::pin!(future);
    let output = std::future::poll_fn(|cx| {
        let previous = ACTIVE_READ.with(|active| active.replace(Some(trace.clone())));
        let _scope = ReadScope(previous);
        std::future::Future::poll(future.as_mut(), cx)
    })
    .await;
    let spaces = std::mem::take(&mut trace.lock().spaces);
    (output, spaces.into_iter().map(Into::into).collect())
}

/// No trace snapshot, timer or allocation is needed without a collector.
pub fn enabled() -> bool {
    ACTIVE_READ.with(|active| active.borrow().is_some())
}

/// Repeated scans of a space accumulate work in its first-read position.
pub fn record_space(read: SpaceRead) {
    ACTIVE_READ.with(|active| {
        let active = active.borrow();
        let Some(trace) = active.as_ref() else { return };
        let mut trace = trace.lock();
        if let Some(first) = trace
            .spaces
            .iter_mut()
            .find(|first| first.space == read.space)
        {
            if first.strategy != read.strategy {
                first.strategy = "mixed";
            }
            first.frames_opened = first.frames_opened.saturating_add(read.frames_opened);
            first.rows_scored = first.rows_scored.saturating_add(read.rows_scored);
            first.rows_dropped_dead = first
                .rows_dropped_dead
                .saturating_add(read.rows_dropped_dead);
            first.hits = first.hits.saturating_add(read.hits);
            first.micros = first.micros.saturating_add(read.micros);
        } else {
            trace.record_space(read);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{capture, enabled, record_space};
    use crate::index::read_trace::SpaceRead;
    use brain_storage::frames::Tip;

    fn space_read(space: u8, frames: u64, rows: u64, micros: u64) -> SpaceRead {
        SpaceRead {
            space: [space; 16],
            tip: Tip {
                sequence: 0,
                frames,
                rows,
            },
            coverage: "behind",
            strategy: "rescore",
            frames_opened: frames,
            rows_scored: rows,
            rows_dropped_dead: 2,
            hits: 3,
            micros,
        }
    }

    #[test]
    fn capture_is_scoped_to_each_poll_and_restores_nested_reads() {
        use std::future::Future;
        use std::task::{Context, Poll, Waker};
        let outer = async {
            assert!(enabled());
            record_space(space_read(1, 2, 30, 10));
            let (_, inner) = capture(true, async {
                record_space(space_read(2, 3, 40, 20));
            })
            .await;
            assert_eq!(inner[0].space, [2; 16]);
            assert!(enabled());
            record_space(space_read(1, 1, 20, 5));
            std::future::pending::<()>().await;
        };
        let mut future = Box::pin(capture(true, outer));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(matches!(future.as_mut().poll(&mut cx), Poll::Pending));
        assert!(
            !enabled(),
            "a suspended recall must not collect another request's scans"
        );
        drop(future);
        assert!(!enabled());
    }

    #[test]
    fn repeated_scans_keep_one_section_and_accumulate_reported_work() {
        let (_, spaces) = futures_lite::future::block_on(capture(true, async {
            record_space(space_read(1, 2, 30, 10));
            record_space(space_read(1, 3, 40, 20));
        }));
        assert_eq!(spaces.len(), 1);
        assert_eq!(spaces[0].frames_opened, Some(5));
        assert_eq!(spaces[0].rows_scored, Some(70));
        assert_eq!(spaces[0].latency_micros, 30);
    }

    #[test]
    fn disabled_capture_never_installs_a_collector() {
        let (_, spaces) = futures_lite::future::block_on(capture(false, async {
            assert!(!enabled());
        }));
        assert!(spaces.is_empty());
        assert_eq!(spaces.capacity(), 0);
    }
}
